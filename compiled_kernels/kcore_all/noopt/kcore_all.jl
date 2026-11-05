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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#48085 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#48085, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5705792955e04bcc937d6e598a20f57d(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#48087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#48087, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c9f7ad10b0c74408ba0d705d86324375(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#48088 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#48090 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#48088, #init_arg#48090, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_5987a4849798435eb0dd88a7bbf1b192(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#48088 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#48098 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#48088, #init_arg#48098, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_21853172c5a241298faa19b63d1b6abd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v11,v2,v10,v3,v4,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 4
# arguments: #condition#48088 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#48088, #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4bebe1f46f3f435fb9c111cd2dd0b4a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= false
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #remaining_count#48079 :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #condition#48088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#48088, #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b588ffe27a854d30a10d1e790f8cebcb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#48079 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b28fb3d23260463d8e128522675be87d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#48094 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#48093 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_to_sparse#48093, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_5a224627c134422a916d58a94b0af348(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v21 = 1:v14
            v0[v21] &= !(v1[v21])
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v0[v22],false)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v0,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v1,v2,v3,v12,v11,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_13dbf2667ae34046ae9d7c7586477c20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_67fbe4eeaeeb421cb228767d5959de57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #remaining_stored#48095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f1e4c7af5b944629b4492d5c44f0ce38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_23a2f60a34aa497e9e2f6b33a5fd6b69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v10,v9
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#48094 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#48093 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_to_sparse#48093, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0dfa2c70af5d4392a68493d53f41b2ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v21 = 1:v14
            v0[v21] &= !(v1[v21])
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v0[v22],false)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v0,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v1,v8,v0,v9
    end
end)

# block kernel 13
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_13dbf2667ae34046ae9d7c7586477c20

# block kernel 14
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b9a0a9bd4325454a87a6fc5c72d33d36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        for v18 = 1:v11
            v0[v18] &= !(v1[v18])
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v8,v9
    end
end)

# block kernel 15
# arguments: #remaining_stored#48095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f1e4c7af5b944629b4492d5c44f0ce38

# block kernel 16
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_23a2f60a34aa497e9e2f6b33a5fd6b69

# block kernel 17
# arguments: #remaining_use_dense#48092 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, #remaining_use_dense#48092, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b971defcb6bf4018ae03e3398486b70b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 18
# arguments: #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_267d1d400c02497c8be2d11868bfc5b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b1e84553ecad46a883c6198f645a5bf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #degree#48080, #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e3d2c41ab0e6450fbbeab12e4df067ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#48102 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#48100 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#48101 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_to_sparse#48101, #frontier_use_dense#48100, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f373bb32a7ea4169874b9c2531404ed2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],(v1[v23] <= v2[]))
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v3,v4,v5,v6,v7,v8,v2,v0,v9
    end
end)

# block kernel 22
# arguments: #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#48100 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_use_dense#48100, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6010c9927de242d991feb475281ac5d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bfad9fc3962e4c2a964652a4def1b96c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #frontier_stored#48103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#48100 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_use_dense#48100, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_571fc0b396fb4cbf86bcb96eab3718cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v11,v3,v4,v5,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 25
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#48100 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_use_dense#48100, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c2a0e4a120f1424db40985ebe9a10a6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[v19] <<Finch.initwrite(false)>>= v0[v19]
        end
        return v10,v1,v2,v3,v4,v5,v6,v0,v7,v8,v9
    end
end)

# block kernel 26
# arguments: #frontier_use_dense#48100 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_8302c88fa14e4685b5ea1cc067c0a24d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_6c93834afa4c453195502f5f383b2a3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_20e5b30890554d7b8d099ff43e91d7fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #degree#48080, #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0ef9f931e73f4b00868dd03b61999e7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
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
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#48106 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#48104 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#48105 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_to_sparse#48105, #frontier_use_dense#48104, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7cb7d031843a43bca88605d02d60d479(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v10 .= false
        for v23 = 1:v14
            v10[v23] <<Finch.initwrite(false)>>= Finch.and(v0[v23],(v1[v23] <= v2[]))
        end
        v11 .= 0
        for v24 = 1:v22
            v11[] += !isequal(v10[v24],false)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v10,v13,v12,v0,v3,v4,v5,v6,v7,v2,v8,v9
    end
end)

# block kernel 31
# arguments: #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#48104 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_use_dense#48104, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_6010c9927de242d991feb475281ac5d5

# block kernel 32
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#48080 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_05b515f2811a4ae2af25597af7c3d4c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #frontier_stored#48107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#48104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_use_dense#48104, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_571fc0b396fb4cbf86bcb96eab3718cf

# block kernel 34
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#48104 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#48097, #frontier_use_dense#48104, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c2a0e4a120f1424db40985ebe9a10a6e

# block kernel 35
# arguments: #frontier_use_dense#48104 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8302c88fa14e4685b5ea1cc067c0a24d

# block kernel 36
# arguments: #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f382b907fbb944f981d9688010d722e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d2967aa59fdf4c72a7fce65926202f02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v11,v8,v9,v10
    end
end)

# block kernel 38
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#48097 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#48088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#48088, #frontier_alt#48097, #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_dense#48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3934b6feb19c4ac19109c46ac24cb68e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v12,v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #remaining_in_dense#48091 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#48096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_in_dense#48099, #remaining_alt#48089, #remaining_in_alt#48096, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3f0868eba50e45669a3492b9e7d2557d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 40
# arguments: #remaining_alt#48089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#48099 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_in_dense#48099, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9b3dab025b4144b78338b0738b8efda3(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v14 = 1:v8
            v7[v14] <<Finch.initwrite(false)>>= v0[v14]
        end
        return v1,v2,v3,v4,v5,v7,v6
    end
end)

# block kernel 41
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#48087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#48087, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73d813a8c1f04f9cb9c2afc05b11855a(v0,v1,v2,v3,v4,v5,v6)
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
    local _init_arg_48085, decomp, degree, remaining, remaining_count, k, _condition_48087, frontier, frontier_count, _condition_48088, _init_arg_48090, _remaining_alt_48089, _remaining_in_dense_48091, _init_arg_48098, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_count_48079, delta, _degree_48080, _remaining_nnz_48094, _remaining_use_dense_48092, _remaining_to_sparse_48093, _remaining_stored_48095, _frontier_nnz_48102, _frontier_use_dense_48100, _frontier_to_sparse_48101, _frontier_stored_48103, _frontier_nnz_48106, _frontier_use_dense_48104, _frontier_to_sparse_48105, _frontier_stored_48107, _remaining_in_alt_48096
    glam_args = (G, )
    _init_arg_48085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_48085, G, ) = kernel_5705792955e04bcc937d6e598a20f57d(G, _init_arg_48085)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_48085[]))), Int(_init_arg_48085[])))
    _init_arg_48085 = glam_release!(_init_arg_48085, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_48087 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_48087, G, decomp, degree, k, remaining, remaining_count, ) = kernel_c9f7ad10b0c74408ba0d705d86324375(G, decomp, degree, remaining, remaining_count, k, _condition_48087, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    while _condition_48087[]
        _condition_48087 = glam_release!(_condition_48087, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_48088 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_48090 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_48088, _init_arg_48090, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_5987a4849798435eb0dd88a7bbf1b192(k, degree, remaining, decomp, G, remaining_count, frontier, frontier_count, _condition_48088, _init_arg_48090, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_48089 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_48090[]))), Int(_init_arg_48090[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_48090[])), Finch.PlusOneVector(Int64[])))
        _init_arg_48090 = glam_release!(_init_arg_48090, glam_args)
        _remaining_in_dense_48091 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_48098 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_48088, _init_arg_48098, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_21853172c5a241298faa19b63d1b6abd(frontier, _condition_48088, _remaining_alt_48089, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_48091, _init_arg_48098)
        _frontier_alt_48097 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_48098[]))), Int(_init_arg_48098[])))
        _init_arg_48098 = glam_release!(_init_arg_48098, glam_args)
        _frontier_in_dense_48099 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_48088, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_4bebe1f46f3f435fb9c111cd2dd0b4a1(_condition_48088, _frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_48099)
        while _condition_48088[]
            _condition_48088 = glam_release!(_condition_48088, glam_args)
            _remaining_count_48079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            _degree_48080 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            _condition_48088 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            glam_release!(remaining_count, glam_args)
            (_condition_48088, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_b588ffe27a854d30a10d1e790f8cebcb(remaining_count, frontier_count, remaining, frontier, G, degree, k, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, decomp, _remaining_count_48079, delta, _degree_48080, _condition_48088, finch_size(remaining, 0), finch_size(frontier, 0), finch_size(G, 1))
            delta = glam_release!(delta, glam_args)
            while _condition_48088[]
                _condition_48088 = glam_release!(_condition_48088, glam_args)
                _remaining_count_48079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b28fb3d23260463d8e128522675be87d(remaining_count, frontier_count, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, _remaining_count_48079)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_48099[]
                    if _remaining_in_dense_48091[]
                        _remaining_in_dense_48091 = glam_release!(_remaining_in_dense_48091, glam_args)
                        _remaining_nnz_48094 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_48092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_48093 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_to_sparse_48093, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5a224627c134422a916d58a94b0af348(remaining, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_48094, _remaining_use_dense_48092, _remaining_to_sparse_48093, finch_size(remaining, 0), finch_size(_frontier_alt_48097, 0))
                        _remaining_nnz_48094 = glam_release!(_remaining_nnz_48094, glam_args)
                        if _remaining_to_sparse_48093[]
                            _remaining_to_sparse_48093 = glam_release!(_remaining_to_sparse_48093, glam_args)
                            _remaining_alt_48089 = glam_release!(_remaining_alt_48089, glam_args)
                            _remaining_alt_48089 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_13dbf2667ae34046ae9d7c7586477c20(remaining, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_48089, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_48093 = glam_release!(_remaining_to_sparse_48093, glam_args)
                        end
                    else
                        _remaining_in_dense_48091 = glam_release!(_remaining_in_dense_48091, glam_args)
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_67fbe4eeaeeb421cb228767d5959de57(_remaining_alt_48089, _frontier_alt_48097, _frontier_in_dense_48099, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_48097, 0))
                        _remaining_stored_48095 = glam_dimension_size(_remaining_alt_48089, 0)
                        _remaining_use_dense_48092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f1e4c7af5b944629b4492d5c44f0ce38(_remaining_stored_48095, _remaining_alt_48089, _frontier_alt_48097, _frontier_in_dense_48099, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_48092)
                        _remaining_stored_48095 = glam_release!(_remaining_stored_48095, glam_args)
                        if _remaining_use_dense_48092[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_48089, 0), ))
                            (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_23a2f60a34aa497e9e2f6b33a5fd6b69(_remaining_alt_48089, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_48089, 0))
                        end
                    end
                else
                    if _remaining_in_dense_48091[]
                        _remaining_in_dense_48091 = glam_release!(_remaining_in_dense_48091, glam_args)
                        _remaining_nnz_48094 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_48092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_48093 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_to_sparse_48093, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0dfa2c70af5d4392a68493d53f41b2ba(remaining, frontier, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, G, decomp, degree, k, remaining_count, _remaining_nnz_48094, _remaining_use_dense_48092, _remaining_to_sparse_48093, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_48094 = glam_release!(_remaining_nnz_48094, glam_args)
                        if _remaining_to_sparse_48093[]
                            _remaining_to_sparse_48093 = glam_release!(_remaining_to_sparse_48093, glam_args)
                            _remaining_alt_48089 = glam_release!(_remaining_alt_48089, glam_args)
                            _remaining_alt_48089 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_13dbf2667ae34046ae9d7c7586477c20(remaining, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_48089, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_48093 = glam_release!(_remaining_to_sparse_48093, glam_args)
                        end
                    else
                        _remaining_in_dense_48091 = glam_release!(_remaining_in_dense_48091, glam_args)
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b9a0a9bd4325454a87a6fc5c72d33d36(_remaining_alt_48089, frontier, _frontier_alt_48097, _frontier_in_dense_48099, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_48095 = glam_dimension_size(_remaining_alt_48089, 0)
                        _remaining_use_dense_48092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f1e4c7af5b944629b4492d5c44f0ce38(_remaining_stored_48095, _remaining_alt_48089, _frontier_alt_48097, _frontier_in_dense_48099, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_48092)
                        _remaining_stored_48095 = glam_release!(_remaining_stored_48095, glam_args)
                        if _remaining_use_dense_48092[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_48089, 0), ))
                            (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_23a2f60a34aa497e9e2f6b33a5fd6b69(_remaining_alt_48089, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_48089, 0))
                        end
                    end
                end
                _remaining_in_dense_48091 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, _remaining_use_dense_48092, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b971defcb6bf4018ae03e3398486b70b(_remaining_use_dense_48092, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_48091)
                if _remaining_use_dense_48092[]
                    _remaining_use_dense_48092 = glam_release!(_remaining_use_dense_48092, glam_args)
                    if _frontier_in_dense_48099[]
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_267d1d400c02497c8be2d11868bfc5b3(_frontier_alt_48097, G, remaining, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_48097, 0), finch_size(G, 1))
                    else
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_b1e84553ecad46a883c6198f645a5bf4(frontier, G, remaining, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    _degree_48080 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (_degree_48080, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e3d2c41ab0e6450fbbeab12e4df067ab(remaining, degree, delta, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, frontier, k, remaining_count, _degree_48080, finch_size(remaining, 0), finch_size(_degree_48080, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_48099[]
                        _frontier_in_dense_48099 = glam_release!(_frontier_in_dense_48099, glam_args)
                        _frontier_alt_48097 = glam_release!(_frontier_alt_48097, glam_args)
                        _frontier_alt_48097 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_48102 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_48100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_48101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_to_sparse_48101, _frontier_use_dense_48100, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f373bb32a7ea4169874b9c2531404ed2(remaining, _degree_48080, k, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, remaining_count, _frontier_alt_48097, _frontier_nnz_48102, _frontier_use_dense_48100, _frontier_to_sparse_48101, finch_size(remaining, 0), finch_size(_frontier_alt_48097, 0))
                        _degree_48080 = glam_release!(_degree_48080, glam_args)
                        _frontier_nnz_48102 = glam_release!(_frontier_nnz_48102, glam_args)
                        if _frontier_to_sparse_48101[]
                            _frontier_to_sparse_48101 = glam_release!(_frontier_to_sparse_48101, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_48097, 0), ))
                            (_frontier_alt_48097, _frontier_use_dense_48100, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6010c9927de242d991feb475281ac5d5(_frontier_alt_48097, _frontier_use_dense_48100, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_48097, 0))
                        else
                            _frontier_to_sparse_48101 = glam_release!(_frontier_to_sparse_48101, glam_args)
                        end
                    else
                        _frontier_in_dense_48099 = glam_release!(_frontier_in_dense_48099, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bfad9fc3962e4c2a964652a4def1b96c(remaining, _degree_48080, k, _frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_48080 = glam_release!(_degree_48080, glam_args)
                        _frontier_stored_48103 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_48100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_use_dense_48100, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_571fc0b396fb4cbf86bcb96eab3718cf(_frontier_stored_48103, frontier, _frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_48100)
                        _frontier_stored_48103 = glam_release!(_frontier_stored_48103, glam_args)
                        if _frontier_use_dense_48100[]
                            _frontier_alt_48097 = glam_release!(_frontier_alt_48097, glam_args)
                            _frontier_alt_48097 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (_frontier_alt_48097, _frontier_use_dense_48100, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c2a0e4a120f1424db40985ebe9a10a6e(frontier, _frontier_use_dense_48100, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_48097, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_48099 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8302c88fa14e4685b5ea1cc067c0a24d(_frontier_use_dense_48100, _frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_48099)
                    _frontier_use_dense_48100 = glam_release!(_frontier_use_dense_48100, glam_args)
                else
                    _remaining_use_dense_48092 = glam_release!(_remaining_use_dense_48092, glam_args)
                    if _frontier_in_dense_48099[]
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_6c93834afa4c453195502f5f383b2a3f(_frontier_alt_48097, G, _remaining_alt_48089, _frontier_in_dense_48099, _remaining_in_dense_48091, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_48097, 0), finch_size(G, 1))
                    else
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_20e5b30890554d7b8d099ff43e91d7fd(frontier, G, _remaining_alt_48089, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_in_dense_48091, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    end
                    _degree_48080 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_48089, 0), ))
                    (_degree_48080, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0ef9f931e73f4b00868dd03b61999e7d(_remaining_alt_48089, degree, delta, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_in_dense_48091, G, decomp, frontier, k, remaining, remaining_count, _degree_48080, finch_size(_remaining_alt_48089, 0), finch_size(_degree_48080, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_48099[]
                        _frontier_in_dense_48099 = glam_release!(_frontier_in_dense_48099, glam_args)
                        _frontier_alt_48097 = glam_release!(_frontier_alt_48097, glam_args)
                        _frontier_alt_48097 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_48089, 0), ))
                        _frontier_nnz_48106 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_48104 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_48105 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_to_sparse_48105, _frontier_use_dense_48104, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7cb7d031843a43bca88605d02d60d479(_remaining_alt_48089, _degree_48080, k, _remaining_in_dense_48091, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_48097, _frontier_nnz_48106, _frontier_use_dense_48104, _frontier_to_sparse_48105, finch_size(_remaining_alt_48089, 0), finch_size(_frontier_alt_48097, 0))
                        _degree_48080 = glam_release!(_degree_48080, glam_args)
                        _frontier_nnz_48106 = glam_release!(_frontier_nnz_48106, glam_args)
                        if _frontier_to_sparse_48105[]
                            _frontier_to_sparse_48105 = glam_release!(_frontier_to_sparse_48105, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_48097, 0), ))
                            (_frontier_alt_48097, _frontier_use_dense_48104, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6010c9927de242d991feb475281ac5d5(_frontier_alt_48097, _frontier_use_dense_48104, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_48097, 0))
                        else
                            _frontier_to_sparse_48105 = glam_release!(_frontier_to_sparse_48105, glam_args)
                        end
                    else
                        _frontier_in_dense_48099 = glam_release!(_frontier_in_dense_48099, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_48089, 0), ))
                        (_frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_05b515f2811a4ae2af25597af7c3d4c3(_remaining_alt_48089, _degree_48080, k, _frontier_alt_48097, _remaining_in_dense_48091, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_48089, 0))
                        _degree_48080 = glam_release!(_degree_48080, glam_args)
                        _frontier_stored_48107 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_48104 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_48097, _frontier_use_dense_48104, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_571fc0b396fb4cbf86bcb96eab3718cf(_frontier_stored_48107, frontier, _frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_48104)
                        _frontier_stored_48107 = glam_release!(_frontier_stored_48107, glam_args)
                        if _frontier_use_dense_48104[]
                            _frontier_alt_48097 = glam_release!(_frontier_alt_48097, glam_args)
                            _frontier_alt_48097 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (_frontier_alt_48097, _frontier_use_dense_48104, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c2a0e4a120f1424db40985ebe9a10a6e(frontier, _frontier_use_dense_48104, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_48097, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_48099 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8302c88fa14e4685b5ea1cc067c0a24d(_frontier_use_dense_48104, _frontier_alt_48097, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_48099)
                    _frontier_use_dense_48104 = glam_release!(_frontier_use_dense_48104, glam_args)
                end
                if _frontier_in_dense_48099[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_f382b907fbb944f981d9688010d722e3(_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_48097, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d2967aa59fdf4c72a7fce65926202f02(frontier, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_48088 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_condition_48088, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3934b6feb19c4ac19109c46ac24cb68e(frontier_count, _frontier_alt_48097, _frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_dense_48091, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_48088)
            end
            _condition_48088 = glam_release!(_condition_48088, glam_args)
            break
        end
        _condition_48088 = glam_release!(_condition_48088, glam_args)
        _remaining_in_alt_48096 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_frontier_in_dense_48099, _remaining_alt_48089, _remaining_in_alt_48096, G, decomp, degree, k, remaining, remaining_count, ) = kernel_3f0868eba50e45669a3492b9e7d2557d(_remaining_in_dense_48091, _frontier_in_dense_48099, _remaining_alt_48089, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_48096)
        _frontier_alt_48097 = glam_release!(_frontier_alt_48097, glam_args)
        _remaining_in_dense_48091 = glam_release!(_remaining_in_dense_48091, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_48096[]
            _remaining_in_alt_48096 = glam_release!(_remaining_in_alt_48096, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_48089, 0), ))
            (_frontier_in_dense_48099, G, decomp, degree, k, remaining, remaining_count, ) = kernel_9b3dab025b4144b78338b0738b8efda3(_remaining_alt_48089, _frontier_in_dense_48099, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_48089, 0))
            _remaining_alt_48089 = glam_release!(_remaining_alt_48089, glam_args)
        else
            _remaining_in_alt_48096 = glam_release!(_remaining_in_alt_48096, glam_args)
            _remaining_alt_48089 = glam_release!(_remaining_alt_48089, glam_args)
        end
        if _frontier_in_dense_48099[]
            _frontier_in_dense_48099 = glam_release!(_frontier_in_dense_48099, glam_args)
        else
            _frontier_in_dense_48099 = glam_release!(_frontier_in_dense_48099, glam_args)
        end
        _condition_48087 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_48087, G, decomp, degree, k, remaining, remaining_count, ) = kernel_73d813a8c1f04f9cb9c2afc05b11855a(remaining_count, G, decomp, degree, k, remaining, _condition_48087)
    end
    _condition_48087 = glam_release!(_condition_48087, glam_args)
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
