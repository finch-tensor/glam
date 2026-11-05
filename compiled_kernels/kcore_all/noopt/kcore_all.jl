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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#22592 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#22592, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_512fe6a57aa1405ca8d9d1574a08ed92(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22594, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_09b180b082264b1087c1e3152807e87c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22595 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22597 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#22595, #init_arg#22597, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f714619b2816416f8f43d7d7238a0d3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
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
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v8,v9,v4,v3,v1,v6,v7,v0,v2,v5
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#22595 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22605 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#22595, #init_arg#22605, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9c2c65ef3c6d4170b79828f2b7bbbacd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v11,v2,v10,v3,v4,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 4
# arguments: #condition#22595 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22595, #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d4b53d8bc3e84ebaaa79f9dd4d9faa19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= false
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #remaining_count#22586 :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #condition#22595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22595, #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e36fdf7e1ee54ff3bd34dc6d459c9a97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v12 .= 0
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#22586 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_be0a1a1435004be4a61a96e1c8f12cf2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#22601 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#22600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_to_sparse#22600, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7a36764d514b471cafcd4b6cdc8bc749(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v21 = 1:v14
            v0[v21] &= !(v1[v21])
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v0[v22],false)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.01 * finch_size(v0,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v1,v2,v3,v12,v11,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f4d138a269f840b189b851ea8df46cfb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_736c1a3c9d8d4a538a7af2be9d4d4626(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #remaining_stored#22602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2506354c77eb438aa52d4c45be170c48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v1,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_415a1fd31b8944f88808864369cde808(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v10,v9
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#22601 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#22600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_to_sparse#22600, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_58de74795fdf4fb78e85f850d13d54aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v21 = 1:v14
            v0[v21] &= !(v1[v21])
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v0[v22],false)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.01 * finch_size(v0,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v1,v8,v0,v9
    end
end)

# block kernel 13
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f4d138a269f840b189b851ea8df46cfb

# block kernel 14
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2fae0b15f49142e2a39e330867b54f0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v8,v9
    end
end)

# block kernel 15
# arguments: #remaining_stored#22602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_2506354c77eb438aa52d4c45be170c48

# block kernel 16
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_415a1fd31b8944f88808864369cde808

# block kernel 17
# arguments: #remaining_use_dense#22599 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, #remaining_use_dense#22599, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_35920f2da0ac4a97af6284deaadb1830(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 18
# arguments: #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_496a016e394e4c0080301aa3fc250a96(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e679b9740c56467b9b434d596157043a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #degree#22587, #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1e43589f28a04057993bf6b40ea77171(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#22609 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#22607 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#22608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_to_sparse#22608, #frontier_use_dense#22607, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1a9012b1fcc441e3b29c282de25fcc07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],(v1[v23] <= v2[]))
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v8,v2,v0,v9
    end
end)

# block kernel 22
# arguments: #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#22607 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_use_dense#22607, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_132306bbce6d4d93be5d8e61cea7e19b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_76eb69e15b8b410d954c0def1a72bd75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #frontier_stored#22610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#22607 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_use_dense#22607, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_01d55235758343cda666c529f0815f6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v11,v3,v4,v5,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 25
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#22607 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_use_dense#22607, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4eb78608e1164c66899f2b123669a3b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v10,v1,v2,v3,v4,v5,v6,v0,v7,v8,v9
    end
end)

# block kernel 26
# arguments: #frontier_use_dense#22607 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f1621584132743799645a037c977a2b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6b770eca588e4b9bad5894d6fbee2768(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e6dc2f9f86cc4aee8812faddda6f0b4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #degree#22587, #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3238b3bb02a947e68bb4beccdb5f66b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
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
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#22613 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#22611 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#22612 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_to_sparse#22612, #frontier_use_dense#22611, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a7479e903a754f9ba0065cbcca9c265f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],(v1[v23] <= v2[]))
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.01 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v0,v3,v4,v5,v6,v7,v2,v8,v9
    end
end)

# block kernel 31
# arguments: #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#22611 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_use_dense#22611, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_132306bbce6d4d93be5d8e61cea7e19b

# block kernel 32
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#22587 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_cd07bbdc843e499ba1cd062c4b60a6fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #frontier_stored#22614 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#22611 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_use_dense#22611, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_01d55235758343cda666c529f0815f6c

# block kernel 34
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#22611 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#22604, #frontier_use_dense#22611, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_4eb78608e1164c66899f2b123669a3b3

# block kernel 35
# arguments: #frontier_use_dense#22611 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f1621584132743799645a037c977a2b7

# block kernel 36
# arguments: #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a0a849811e684b5c807b94100866c1aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_702b884bf2174acf96deecfba549ab77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v11,v8,v9,v10
    end
end)

# block kernel 38
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#22604 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22595, #frontier_alt#22604, #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_dense#22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a008a0b23332497a84b60b642126a77f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v12,v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #remaining_in_dense#22598 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#22603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_in_dense#22606, #remaining_alt#22596, #remaining_in_alt#22603, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9e725a5e78554780ac2e4e00577dd202(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 40
# arguments: #remaining_alt#22596 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#22606 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_in_dense#22606, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6ffc65ab13864efcaecdf95bf1427c99(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v14 = 1:v8
            v7[v14] <<Finch.initwrite(false)>>= v0[v14]
        end
        return v1,v2,v3,v4,v5,v7,v6
    end
end)

# block kernel 41
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#22594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22594, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8d21885cbe77464e9716cc06a9650464(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function kcore_all(G)
    local _init_arg_22592, decomp, degree, remaining, remaining_count, k, _condition_22594, frontier, frontier_count, _condition_22595, _init_arg_22597, _remaining_alt_22596, _remaining_in_dense_22598, _init_arg_22605, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_count_22586, delta, _degree_22587, _remaining_nnz_22601, _remaining_use_dense_22599, _remaining_to_sparse_22600, _remaining_stored_22602, _frontier_nnz_22609, _frontier_use_dense_22607, _frontier_to_sparse_22608, _frontier_stored_22610, _frontier_nnz_22613, _frontier_use_dense_22611, _frontier_to_sparse_22612, _frontier_stored_22614, _remaining_in_alt_22603
    glam_args = (G, )
    _init_arg_22592 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_22592, G, ) = kernel_512fe6a57aa1405ca8d9d1574a08ed92(G, _init_arg_22592)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_22592[]))), Int(_init_arg_22592[])))
    _init_arg_22592 = glam_release!(_init_arg_22592, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_22594 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_22594, G, decomp, degree, k, remaining, remaining_count, ) = kernel_09b180b082264b1087c1e3152807e87c(G, decomp, degree, remaining, remaining_count, k, _condition_22594, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    while _condition_22594[]
        _condition_22594 = glam_release!(_condition_22594, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_22595 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_22597 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_22595, _init_arg_22597, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_f714619b2816416f8f43d7d7238a0d3b(k, degree, remaining, decomp, G, remaining_count, frontier, frontier_count, _condition_22595, _init_arg_22597, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_22596 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22597[]))), Int(_init_arg_22597[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22597[])), Finch.PlusOneVector(Int64[])))
        _init_arg_22597 = glam_release!(_init_arg_22597, glam_args)
        _remaining_in_dense_22598 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_22605 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_22595, _init_arg_22605, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_9c2c65ef3c6d4170b79828f2b7bbbacd(frontier, _condition_22595, _remaining_alt_22596, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_22598, _init_arg_22605)
        _frontier_alt_22604 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22605[]))), Int(_init_arg_22605[])))
        _init_arg_22605 = glam_release!(_init_arg_22605, glam_args)
        _frontier_in_dense_22606 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_22595, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d4b53d8bc3e84ebaaa79f9dd4d9faa19(_condition_22595, _frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_22606)
        while _condition_22595[]
            _condition_22595 = glam_release!(_condition_22595, glam_args)
            _remaining_count_22586 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            _degree_22587 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            _condition_22595 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            glam_release!(remaining_count, glam_args)
            (_condition_22595, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_e36fdf7e1ee54ff3bd34dc6d459c9a97(remaining_count, frontier_count, remaining, frontier, G, degree, k, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, decomp, _remaining_count_22586, delta, _degree_22587, _condition_22595, finch_size(remaining, 0), finch_size(frontier, 0), finch_size(G, 1))
            delta = glam_release!(delta, glam_args)
            while _condition_22595[]
                _condition_22595 = glam_release!(_condition_22595, glam_args)
                _remaining_count_22586 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_be0a1a1435004be4a61a96e1c8f12cf2(remaining_count, frontier_count, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, _remaining_count_22586)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_22606[]
                    if _remaining_in_dense_22598[]
                        _remaining_in_dense_22598 = glam_release!(_remaining_in_dense_22598, glam_args)
                        _remaining_nnz_22601 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_22599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_22600 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_to_sparse_22600, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7a36764d514b471cafcd4b6cdc8bc749(remaining, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_22601, _remaining_use_dense_22599, _remaining_to_sparse_22600, finch_size(remaining, 0), finch_size(_frontier_alt_22604, 0))
                        _remaining_nnz_22601 = glam_release!(_remaining_nnz_22601, glam_args)
                        if _remaining_to_sparse_22600[]
                            _remaining_to_sparse_22600 = glam_release!(_remaining_to_sparse_22600, glam_args)
                            _remaining_alt_22596 = glam_release!(_remaining_alt_22596, glam_args)
                            _remaining_alt_22596 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f4d138a269f840b189b851ea8df46cfb(remaining, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_22596, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_22600 = glam_release!(_remaining_to_sparse_22600, glam_args)
                        end
                    else
                        _remaining_in_dense_22598 = glam_release!(_remaining_in_dense_22598, glam_args)
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_736c1a3c9d8d4a538a7af2be9d4d4626(_remaining_alt_22596, _frontier_alt_22604, _frontier_in_dense_22606, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_22604, 0))
                        _remaining_stored_22602 = glam_dimension_size(_remaining_alt_22596, 0)
                        _remaining_use_dense_22599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2506354c77eb438aa52d4c45be170c48(_remaining_stored_22602, _remaining_alt_22596, _frontier_alt_22604, _frontier_in_dense_22606, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_22599)
                        _remaining_stored_22602 = glam_release!(_remaining_stored_22602, glam_args)
                        if _remaining_use_dense_22599[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_22596, 0), ))
                            (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_415a1fd31b8944f88808864369cde808(_remaining_alt_22596, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_22596, 0))
                        end
                    end
                else
                    if _remaining_in_dense_22598[]
                        _remaining_in_dense_22598 = glam_release!(_remaining_in_dense_22598, glam_args)
                        _remaining_nnz_22601 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_22599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_22600 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_to_sparse_22600, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_58de74795fdf4fb78e85f850d13d54aa(remaining, frontier, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, G, decomp, degree, k, remaining_count, _remaining_nnz_22601, _remaining_use_dense_22599, _remaining_to_sparse_22600, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_22601 = glam_release!(_remaining_nnz_22601, glam_args)
                        if _remaining_to_sparse_22600[]
                            _remaining_to_sparse_22600 = glam_release!(_remaining_to_sparse_22600, glam_args)
                            _remaining_alt_22596 = glam_release!(_remaining_alt_22596, glam_args)
                            _remaining_alt_22596 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f4d138a269f840b189b851ea8df46cfb(remaining, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_22596, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_22600 = glam_release!(_remaining_to_sparse_22600, glam_args)
                        end
                    else
                        _remaining_in_dense_22598 = glam_release!(_remaining_in_dense_22598, glam_args)
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2fae0b15f49142e2a39e330867b54f0a(_remaining_alt_22596, frontier, _frontier_alt_22604, _frontier_in_dense_22606, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_22602 = glam_dimension_size(_remaining_alt_22596, 0)
                        _remaining_use_dense_22599 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2506354c77eb438aa52d4c45be170c48(_remaining_stored_22602, _remaining_alt_22596, _frontier_alt_22604, _frontier_in_dense_22606, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_22599)
                        _remaining_stored_22602 = glam_release!(_remaining_stored_22602, glam_args)
                        if _remaining_use_dense_22599[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_22596, 0), ))
                            (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_415a1fd31b8944f88808864369cde808(_remaining_alt_22596, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_22596, 0))
                        end
                    end
                end
                _remaining_in_dense_22598 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, _remaining_use_dense_22599, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_35920f2da0ac4a97af6284deaadb1830(_remaining_use_dense_22599, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_22598)
                if _remaining_use_dense_22599[]
                    _remaining_use_dense_22599 = glam_release!(_remaining_use_dense_22599, glam_args)
                    if _frontier_in_dense_22606[]
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_496a016e394e4c0080301aa3fc250a96(_frontier_alt_22604, G, remaining, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_22604, 0), finch_size(G, 1))
                    else
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_e679b9740c56467b9b434d596157043a(frontier, G, remaining, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    _degree_22587 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (_degree_22587, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1e43589f28a04057993bf6b40ea77171(remaining, degree, delta, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, frontier, k, remaining_count, _degree_22587, finch_size(remaining, 0), finch_size(_degree_22587, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_22606[]
                        _frontier_in_dense_22606 = glam_release!(_frontier_in_dense_22606, glam_args)
                        _frontier_alt_22604 = glam_release!(_frontier_alt_22604, glam_args)
                        _frontier_alt_22604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_22609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_22607 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_22608 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_to_sparse_22608, _frontier_use_dense_22607, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1a9012b1fcc441e3b29c282de25fcc07(remaining, _degree_22587, k, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, remaining_count, _frontier_alt_22604, _frontier_nnz_22609, _frontier_use_dense_22607, _frontier_to_sparse_22608, finch_size(remaining, 0), finch_size(_frontier_alt_22604, 0))
                        _degree_22587 = glam_release!(_degree_22587, glam_args)
                        _frontier_nnz_22609 = glam_release!(_frontier_nnz_22609, glam_args)
                        if _frontier_to_sparse_22608[]
                            _frontier_to_sparse_22608 = glam_release!(_frontier_to_sparse_22608, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_22604, 0), ))
                            (_frontier_alt_22604, _frontier_use_dense_22607, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_132306bbce6d4d93be5d8e61cea7e19b(_frontier_alt_22604, _frontier_use_dense_22607, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_22604, 0))
                        else
                            _frontier_to_sparse_22608 = glam_release!(_frontier_to_sparse_22608, glam_args)
                        end
                    else
                        _frontier_in_dense_22606 = glam_release!(_frontier_in_dense_22606, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_76eb69e15b8b410d954c0def1a72bd75(remaining, _degree_22587, k, _frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_22587 = glam_release!(_degree_22587, glam_args)
                        _frontier_stored_22610 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_22607 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_use_dense_22607, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_01d55235758343cda666c529f0815f6c(_frontier_stored_22610, frontier, _frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_22607)
                        _frontier_stored_22610 = glam_release!(_frontier_stored_22610, glam_args)
                        if _frontier_use_dense_22607[]
                            _frontier_alt_22604 = glam_release!(_frontier_alt_22604, glam_args)
                            _frontier_alt_22604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (_frontier_alt_22604, _frontier_use_dense_22607, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4eb78608e1164c66899f2b123669a3b3(frontier, _frontier_use_dense_22607, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_22604, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_22606 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f1621584132743799645a037c977a2b7(_frontier_use_dense_22607, _frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_22606)
                    _frontier_use_dense_22607 = glam_release!(_frontier_use_dense_22607, glam_args)
                else
                    _remaining_use_dense_22599 = glam_release!(_remaining_use_dense_22599, glam_args)
                    if _frontier_in_dense_22606[]
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_6b770eca588e4b9bad5894d6fbee2768(_frontier_alt_22604, G, _remaining_alt_22596, _frontier_in_dense_22606, _remaining_in_dense_22598, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_22604, 0), finch_size(G, 1))
                    else
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_e6dc2f9f86cc4aee8812faddda6f0b4d(frontier, G, _remaining_alt_22596, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_in_dense_22598, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    _degree_22587 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_22596, 0), ))
                    (_degree_22587, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3238b3bb02a947e68bb4beccdb5f66b2(_remaining_alt_22596, degree, delta, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_in_dense_22598, G, decomp, frontier, k, remaining, remaining_count, _degree_22587, finch_size(_remaining_alt_22596, 0), finch_size(_degree_22587, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_22606[]
                        _frontier_in_dense_22606 = glam_release!(_frontier_in_dense_22606, glam_args)
                        _frontier_alt_22604 = glam_release!(_frontier_alt_22604, glam_args)
                        _frontier_alt_22604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_22596, 0), ))
                        _frontier_nnz_22613 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_22611 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_22612 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_to_sparse_22612, _frontier_use_dense_22611, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a7479e903a754f9ba0065cbcca9c265f(_remaining_alt_22596, _degree_22587, k, _remaining_in_dense_22598, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_22604, _frontier_nnz_22613, _frontier_use_dense_22611, _frontier_to_sparse_22612, finch_size(_remaining_alt_22596, 0), finch_size(_frontier_alt_22604, 0))
                        _degree_22587 = glam_release!(_degree_22587, glam_args)
                        _frontier_nnz_22613 = glam_release!(_frontier_nnz_22613, glam_args)
                        if _frontier_to_sparse_22612[]
                            _frontier_to_sparse_22612 = glam_release!(_frontier_to_sparse_22612, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_22604, 0), ))
                            (_frontier_alt_22604, _frontier_use_dense_22611, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_132306bbce6d4d93be5d8e61cea7e19b(_frontier_alt_22604, _frontier_use_dense_22611, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_22604, 0))
                        else
                            _frontier_to_sparse_22612 = glam_release!(_frontier_to_sparse_22612, glam_args)
                        end
                    else
                        _frontier_in_dense_22606 = glam_release!(_frontier_in_dense_22606, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_22596, 0), ))
                        (_frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cd07bbdc843e499ba1cd062c4b60a6fb(_remaining_alt_22596, _degree_22587, k, _frontier_alt_22604, _remaining_in_dense_22598, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_22596, 0))
                        _degree_22587 = glam_release!(_degree_22587, glam_args)
                        _frontier_stored_22614 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_22611 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_22604, _frontier_use_dense_22611, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_01d55235758343cda666c529f0815f6c(_frontier_stored_22614, frontier, _frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_22611)
                        _frontier_stored_22614 = glam_release!(_frontier_stored_22614, glam_args)
                        if _frontier_use_dense_22611[]
                            _frontier_alt_22604 = glam_release!(_frontier_alt_22604, glam_args)
                            _frontier_alt_22604 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (_frontier_alt_22604, _frontier_use_dense_22611, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4eb78608e1164c66899f2b123669a3b3(frontier, _frontier_use_dense_22611, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_22604, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_22606 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f1621584132743799645a037c977a2b7(_frontier_use_dense_22611, _frontier_alt_22604, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_22606)
                    _frontier_use_dense_22611 = glam_release!(_frontier_use_dense_22611, glam_args)
                end
                if _frontier_in_dense_22606[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_a0a849811e684b5c807b94100866c1aa(_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_22604, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_702b884bf2174acf96deecfba549ab77(frontier, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_22595 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_condition_22595, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_a008a0b23332497a84b60b642126a77f(frontier_count, _frontier_alt_22604, _frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_dense_22598, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_22595)
            end
            _condition_22595 = glam_release!(_condition_22595, glam_args)
            break
        end
        _condition_22595 = glam_release!(_condition_22595, glam_args)
        _remaining_in_alt_22603 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_frontier_in_dense_22606, _remaining_alt_22596, _remaining_in_alt_22603, G, decomp, degree, k, remaining, remaining_count, ) = kernel_9e725a5e78554780ac2e4e00577dd202(_remaining_in_dense_22598, _frontier_in_dense_22606, _remaining_alt_22596, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_22603)
        _frontier_alt_22604 = glam_release!(_frontier_alt_22604, glam_args)
        _remaining_in_dense_22598 = glam_release!(_remaining_in_dense_22598, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_22603[]
            _remaining_in_alt_22603 = glam_release!(_remaining_in_alt_22603, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_22596, 0), ))
            (_frontier_in_dense_22606, G, decomp, degree, k, remaining, remaining_count, ) = kernel_6ffc65ab13864efcaecdf95bf1427c99(_remaining_alt_22596, _frontier_in_dense_22606, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_22596, 0))
            _remaining_alt_22596 = glam_release!(_remaining_alt_22596, glam_args)
        else
            _remaining_in_alt_22603 = glam_release!(_remaining_in_alt_22603, glam_args)
            _remaining_alt_22596 = glam_release!(_remaining_alt_22596, glam_args)
        end
        if _frontier_in_dense_22606[]
            _frontier_in_dense_22606 = glam_release!(_frontier_in_dense_22606, glam_args)
        else
            _frontier_in_dense_22606 = glam_release!(_frontier_in_dense_22606, glam_args)
        end
        _condition_22594 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_22594, G, decomp, degree, k, remaining, remaining_count, ) = kernel_8d21885cbe77464e9716cc06a9650464(remaining_count, G, decomp, degree, k, remaining, _condition_22594)
    end
    _condition_22594 = glam_release!(_condition_22594, glam_args)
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
