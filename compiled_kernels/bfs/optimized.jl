module Glam_bfs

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

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The out-degrees of the Dense(SparseList) matrix A, as a Dense vector of
# Int64 with fill 0: row i holds ptr[i+1] - ptr[i] entries, so this reads only
# the ptr vector instead of iterating over the matrix.
function glam_out_degree(A)
    ptr = A.lvl.lvl.ptr.data
    n = A.lvl.shape
    deg = Vector{Int64}(undef, n)
    @inbounds for i in 1:n
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, deg), n))
end

# Stored entry counts the GLAM backend computes outside of Finch kernels.

# The number of entries the innermost level of A stores, as an Int64 scalar
# with fill 0. A Dense level stores every position, and a sparse level the
# positions its ptr vector spans, so this reads no index or value vector.
function glam_stored(A)
    n = glam_stored_positions(A.lvl, 1)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[n]))
end

glam_stored_positions(lvl::Finch.ElementLevel, n) = n

function glam_stored_positions(lvl::Finch.DenseLevel, n)
    return glam_stored_positions(lvl.lvl, n * lvl.shape)
end

function glam_stored_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
    n,
)
    return glam_stored_positions(lvl.lvl, lvl.ptr[n + 1] - lvl.ptr[1])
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#463 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#463, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_8f96b66cc7b74813bb84a6032864097d(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#464 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#464, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a6b084568a87489f9bceecabc3b588b6(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_aeda31d1e0bb450b957fe193cacffe72(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= 1
        return v0,v1,v3,v2
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#474 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#475 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#474, #init_arg#475, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_975d6eb20c14465485c4ef6d675de8b3(v0,v1,v2,v3,v4,v5)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v5,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#466_staged#526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#466, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d64cb4575426491396ffdfa4e67faf77(v0,v1,v2,v3,v4,v5,v6,v7,v12,v13)
        v5 .= false
        for v14 = 1:v6
            for v15 = 1:v7
                if !isequal(v0[v15,v14],false)
                    v5[v14,v15] <<Finch.initwrite(false)>>= v0[v15,v14]
                end
            end
        end
        v4 .= false
        for v16 = 1:v12
            for v17 = 1:v13
                if !isequal(v5[v17,v16],false)
                    v4[v17,v16] <<Finch.initwrite(false)>>= v5[v17,v16]
                end
            end
        end
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 5
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#478 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_T#466, #G_degree#469, #init_arg#478, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1f89c145fd59494fac71256e43523e97(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v6,v3,v0,v4,v5
    end
end)

# block kernel 6
# arguments: #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #changed#476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#466, #G_degree#469, #changed#476, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fecb742b633c43958dd6bc832820a1ec(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v6,v2,v3,v4,v5
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_prev#477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #G_T#466, #G_degree#469, #frontier_prev#477, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_c44ce324e50e4f9292d70f4cdab7c0be(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= false
        for v15 = 1:v7
            if !isequal(v0[v15],false)
                v6[v15] <<Finch.initwrite(false)>>= v0[v15]
            end
        end
        for v16 = 1:v7
            v1[v16] |= (v0[v16] * v2[])
        end
        return v3,v4,v6,v5,v0,v2,v1
    end
end)

# block kernel 8
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_stored#467 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_prev#477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#470 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#466, #G_degree#469, #frontier_prev#477, #push_pull_condition#472, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
    Finch.@finch_kernel function kernel_de3f6069dfa54aada9867595035be50c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v8 .= 0.0
        for v20 = 1:v12
            v8[] += ifelse(!isequal(v0[v20],false),v1[v20],0.0)
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= min(finch_size(v2,0),finch_size(v3,0))
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min((v8[] / max(min(v4[],finch_size(v5,0)),1)),finch_size(v3,0)))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v9[] <= v10[])
        return v2,v1,v6,v11,v5,v0,v7,v3
    end
end)

# block kernel 9
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_prev#477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#462 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#650 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: #G_T#466, #G_degree#469, #frontier#462, #frontier_prev#477, G, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.ShortCircuitScalar{false, Bool}()
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_462711dc4cb24a8e9268abb50aa19304(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= false
        for v18 = 1:v10
            if isequal(v2[v18],0)
                v8 .= false
                for v19 = 1:v9
                    v8[] |= Finch.and(Finch.and(v0[Finch.follow(v19)],v1[v19,v18]),isequal(v2[v18],0))
                end
                if !isequal(v8[],false)
                    v7[v18] |= v8[]
                end
            end
        end
        return v1,v3,v7,v4,v5,v6,v2
    end
end)

# block kernel 10
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_prev#477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#462 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #G_T#466, #G_degree#469, #frontier#462, #frontier_prev#477, G, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_e461c14e9ca04a9689821e1c5d648cda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v7 .= false
        for v17 = 1:v8
            if !isequal(v0[v17],false)
                for v18 = 1:v10
                    if !isequal(Finch.and(Finch.and(v0[v17],v1[v18,v17]),isequal(v2[v18],0)),false)
                        v7[v18] |= Finch.and(Finch.and(v0[v17],v1[v18,v17]),isequal(v2[v18],0))
                    end
                end
            end
        end
        return v3,v4,v7,v5,v1,v6,v2
    end
end)

# block kernel 11
# arguments: #frontier#462 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_prev#477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#466 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#469 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#466, #G_degree#469, #changed#476, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_baa0eb789198478382fd2c56128563e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v17)
        v7 .= false
        for v18 = 1:v9
            if !isequal(v0[v18],false)
                v7[v18] <<Finch.initwrite(false)>>= v0[v18]
            end
        end
        v1[] += 1
        v8 .= false
        for v19 = 1:v17
            v8[] |= !isequal(v7[v19],v2[v19])
        end
        return v3,v4,v8,v5,v7,v1,v6
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1, 1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function bfs(G, source)
    local _init_arg_463, frontier, _init_arg_464, visited, level_idx, __G_T_466_found_473, _G_T_466, _init_arg_474, _init_arg_475, __G_T_466_staged_526, _G_degree_469, _init_arg_478, _changed_476, _frontier_prev_477, _frontier_stored_467, _push_pull_degree_sum_468, _push_pull_cost_470, _push_pull_cost_471, _push_pull_condition_472, _frontier_462, _short_circuit_650
    glam_args = (G, source, )
    _init_arg_463 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_463, G, source, ) = kernel_8f96b66cc7b74813bb84a6032864097d(G, source, _init_arg_463)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_463[]))), Int(_init_arg_463[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_463[])), Finch.PlusOneVector(Int64[])))
    _init_arg_463 = glam_release!(_init_arg_463, glam_args)
    _init_arg_464 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_464, G, frontier, ) = kernel_a6b084568a87489f9bceecabc3b588b6(frontier, source, G, _init_arg_464)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_464[]))), Int(_init_arg_464[])))
    _init_arg_464 = glam_release!(_init_arg_464, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (G, frontier, level_idx, visited, ) = kernel_aeda31d1e0bb450b957fe193cacffe72(G, frontier, visited, level_idx)
    __G_T_466_found_473 = glam_has_transpose(G, (1, 0,))
    if __G_T_466_found_473[]
        __G_T_466_found_473 = glam_release!(__G_T_466_found_473, glam_args)
        _G_T_466 = glam_transpose(G, (1, 0,))
    else
        __G_T_466_found_473 = glam_release!(__G_T_466_found_473, glam_args)
        _init_arg_474 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_475 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_474, _init_arg_475, G, frontier, level_idx, visited, ) = kernel_975d6eb20c14465485c4ef6d675de8b3(G, frontier, level_idx, visited, _init_arg_474, _init_arg_475)
        _init_arg_474 = glam_release!(_init_arg_474, glam_args)
        _init_arg_475 = glam_release!(_init_arg_475, glam_args)
        _G_T_466 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), finch_size(G, 0), ))
        __G_T_466_staged_526 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), finch_size(G, 0), ))
        (_G_T_466, G, frontier, level_idx, visited, ) = kernel_d64cb4575426491396ffdfa4e67faf77(G, frontier, level_idx, visited, _G_T_466, __G_T_466_staged_526, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_466_staged_526, 0), finch_size(__G_T_466_staged_526, 1))
        __G_T_466_staged_526 = glam_release!(__G_T_466_staged_526, glam_args)
    end
    _G_degree_469 = glam_out_degree(G)
    _init_arg_478 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_G_T_466, _G_degree_469, _init_arg_478, G, frontier, level_idx, visited, ) = kernel_1f89c145fd59494fac71256e43523e97(frontier, _G_T_466, _G_degree_469, G, level_idx, visited, _init_arg_478)
    _init_arg_478 = glam_release!(_init_arg_478, glam_args)
    _changed_476 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_G_T_466, _G_degree_469, _changed_476, G, frontier, level_idx, visited, ) = kernel_fecb742b633c43958dd6bc832820a1ec(_G_T_466, _G_degree_469, G, frontier, level_idx, visited, _changed_476)
    while _changed_476[]
        _changed_476 = glam_release!(_changed_476, glam_args)
        _frontier_prev_477 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), ))
        (_G_T_466, _G_degree_469, _frontier_prev_477, G, frontier, level_idx, visited, ) = kernel_c44ce324e50e4f9292d70f4cdab7c0be(frontier, visited, level_idx, _G_T_466, _G_degree_469, G, _frontier_prev_477, finch_size(frontier, 0))
        _frontier_stored_467 = glam_stored(frontier)
        _push_pull_degree_sum_468 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _push_pull_cost_470 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _push_pull_cost_471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _push_pull_condition_472 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_G_T_466, _G_degree_469, _frontier_prev_477, _push_pull_condition_472, G, frontier, level_idx, visited, ) = kernel_de3f6069dfa54aada9867595035be50c(frontier, _G_degree_469, _G_T_466, visited, _frontier_stored_467, G, _frontier_prev_477, level_idx, _push_pull_degree_sum_468, _push_pull_cost_470, _push_pull_cost_471, _push_pull_condition_472, finch_size(frontier, 0))
        _frontier_stored_467 = glam_release!(_frontier_stored_467, glam_args)
        _push_pull_cost_470 = glam_release!(_push_pull_cost_470, glam_args)
        _push_pull_cost_471 = glam_release!(_push_pull_cost_471, glam_args)
        _push_pull_degree_sum_468 = glam_release!(_push_pull_degree_sum_468, glam_args)
        if _push_pull_condition_472[]
            _push_pull_condition_472 = glam_release!(_push_pull_condition_472, glam_args)
            _frontier_462 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_466, 0), ))
            _short_circuit_650 = Finch.ShortCircuitScalar{false, Bool}()
            (_G_T_466, _G_degree_469, _frontier_462, _frontier_prev_477, G, level_idx, visited, ) = kernel_462711dc4cb24a8e9268abb50aa19304(frontier, _G_T_466, visited, _G_degree_469, _frontier_prev_477, G, level_idx, _frontier_462, _short_circuit_650, finch_size(frontier, 0), finch_size(_G_T_466, 0))
            _short_circuit_650 = glam_release!(_short_circuit_650, glam_args)
            frontier = glam_release!(frontier, glam_args)
        else
            _push_pull_condition_472 = glam_release!(_push_pull_condition_472, glam_args)
            _frontier_462 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
            (_G_T_466, _G_degree_469, _frontier_462, _frontier_prev_477, G, level_idx, visited, ) = kernel_e461c14e9ca04a9689821e1c5d648cda(frontier, G, visited, _G_T_466, _G_degree_469, _frontier_prev_477, level_idx, _frontier_462, finch_size(frontier, 0), finch_size(G, 1))
            frontier = glam_release!(frontier, glam_args)
        end
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_462, 0), ))
        _changed_476 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_G_T_466, _G_degree_469, _changed_476, G, frontier, level_idx, visited, ) = kernel_baa0eb789198478382fd2c56128563e3(_frontier_462, level_idx, _frontier_prev_477, _G_T_466, _G_degree_469, G, visited, frontier, _changed_476, finch_size(_frontier_462, 0), finch_size(frontier, 0))
        _frontier_462 = glam_release!(_frontier_462, glam_args)
        _frontier_prev_477 = glam_release!(_frontier_prev_477, glam_args)
    end
    _changed_476 = glam_release!(_changed_476, glam_args)
    return (visited, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
