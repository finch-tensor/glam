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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#5 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#5, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c305747bc1bd4d6f916a8b5ed78f262a(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#7 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#7, G, decomp, degree, k, remaining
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
    Finch.@finch_kernel function kernel_5f62ab63b4c94fbaa82d28f488f1af86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#7 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9_staged#48 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#9, #condition#7, G, decomp, degree, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a6ec20b9215b44aa89e9f3bc999ab713(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15,v16)
        v7 .= false
        for v17 = 1:v8
            for v18 = 1:v9
                if !isequal(v0[v18,v17],false)
                    v7[v17,v18] <<Finch.initwrite(false)>>= v0[v18,v17]
                end
            end
        end
        v6 .= false
        for v19 = 1:v15
            for v20 = 1:v16
                if !isequal(v7[v20,v19],false)
                    v6[v20,v19] <<Finch.initwrite(false)>>= v7[v20,v19]
                end
            end
        end
        return v6,v1,v0,v2,v3,v4,v5
    end
end)

# block kernel 3
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#8 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, #condition#8, G, decomp, degree, frontier, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8ad760291917495dbe935638f0e191ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v18)
        v8 .= false
        for v19 = 1:v11
            if !isequal(Finch.and(v0[v19],(v1[v19] < v2[])),false)
                v8[v19] <<Finch.initwrite(false)>>= Finch.and(v0[v19],(v1[v19] < v2[]))
            end
        end
        v9 .= 0
        for v20 = 1:v18
            v9[] += v8[v20]
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v3,v4,v5,v10,v6,v7,v1,v8,v2,v0
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, G, decomp, degree, frontier, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_566f40ecf1da485eb70729b62ee08469(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v17 = 1:v9
            if v0[v17]
                v2[v17] := (v1[] - 1)
            end
        end
        for v18 = 1:v9
            v3[v18] &= !(v0[v18])
        end
        return v4,v5,v6,v7,v2,v8,v0,v1,v3
    end
end)

# block kernel 5
# arguments: #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #push_pull_cost#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#14 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, #push_pull_condition#15, G, decomp, degree, frontier, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b4714414633043d29776084b84b5a614(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, G, decomp, degree, delta, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_912017878eea4d70a30eae461adf90cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0
        for v19 = 1:v11
            for v20 = 1:v10
                v9[v19] += Finch.and(v0[Finch.follow(v20)],v1[v20,v19])
            end
        end
        return v2,v1,v3,v4,v5,v6,v9,v7,v8
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, G, decomp, degree, delta, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_694557dc7124449fbada6ed660772135(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= 0
        for v19 = 1:v10
            if !isequal(v0[v19],false)
                for v20 = 1:v12
                    v9[v20] += Finch.and(v0[v19],v1[v20,v19])
                end
            end
        end
        return v2,v3,v4,v1,v5,v6,v9,v7,v8
    end
end)

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #degree#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#8 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, #condition#8, G, decomp, degree, frontier, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_72e0bedc7fbf4043b61b5a95cc9942c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
        v9 .= 0
        for v23 = 1:v13
            v9[v23] <<Finch.initwrite(0)>>= ifelse(v0[v23],(v1[v23] - v2[v23]),0)
        end
        v10 .= false
        for v24 = 1:v13
            if !isequal(Finch.and(v0[v24],(v9[v24] < v3[])),false)
                v10[v24] <<Finch.initwrite(false)>>= Finch.and(v0[v24],(v9[v24] < v3[]))
            end
        end
        v11 .= 0
        for v25 = 1:v22
            v11[] += v10[v25]
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v10,v3,v0
    end
end)

# block kernel 9
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#9_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#7 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9_stored#11, #G_T#9, #G_stored#12, #condition#7, G, decomp, degree, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
    Finch.@finch_kernel function kernel_df77b230b194427a8957e292cb2c9fde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v0[] += 1
        v8 .= 0
        for v17 = 1:v10
            v8[] += v1[v17]
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v2,v3,v4,v9,v5,v6,v7,v0,v1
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
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8()))

function kcore_all(G)
    local _init_arg_5, decomp, degree, remaining, remaining_count, k, _condition_7, __G_T_9_found_16, _G_T_9, __G_T_9_staged_48, _G_stored_12, __G_T_9_stored_11, frontier, frontier_count, _condition_8, _frontier_stored_10, _push_pull_cost_13, _push_pull_cost_14, _push_pull_condition_15, delta, _degree_0
    glam_args = (G, )
    _init_arg_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_5, G, ) = kernel_c305747bc1bd4d6f916a8b5ed78f262a(G, _init_arg_5)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_5[]))), Int(_init_arg_5[])))
    _init_arg_5 = glam_release!(_init_arg_5, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_7 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_7, G, decomp, degree, k, remaining, ) = kernel_5f62ab63b4c94fbaa82d28f488f1af86(G, decomp, degree, remaining, remaining_count, k, _condition_7, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    remaining_count = glam_release!(remaining_count, glam_args)
    __G_T_9_found_16 = glam_has_transpose(G, (1, 0,))
    if __G_T_9_found_16[]
        __G_T_9_found_16 = glam_release!(__G_T_9_found_16, glam_args)
        _G_T_9 = glam_transpose(G, (1, 0,))
    else
        __G_T_9_found_16 = glam_release!(__G_T_9_found_16, glam_args)
        _G_T_9 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
        __G_T_9_staged_48 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
        (_G_T_9, _condition_7, G, decomp, degree, k, remaining, ) = kernel_a6ec20b9215b44aa89e9f3bc999ab713(G, _condition_7, decomp, degree, k, remaining, _G_T_9, __G_T_9_staged_48, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_9_staged_48, 0), finch_size(__G_T_9_staged_48, 1))
        __G_T_9_staged_48 = glam_release!(__G_T_9_staged_48, glam_args)
    end
    _G_stored_12 = glam_dimension_size(G, 1)
    __G_T_9_stored_11 = glam_dimension_size(_G_T_9, 1)
    while _condition_7[]
        _condition_7 = glam_release!(_condition_7, glam_args)
        frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_9_stored_11, _G_T_9, _G_stored_12, _condition_8, G, decomp, degree, frontier, k, remaining, ) = kernel_8ad760291917495dbe935638f0e191ad(remaining, degree, k, __G_T_9_stored_11, _G_T_9, _G_stored_12, G, decomp, frontier, frontier_count, _condition_8, finch_size(remaining, 0), finch_size(frontier, 0))
        frontier_count = glam_release!(frontier_count, glam_args)
        while _condition_8[]
            _condition_8 = glam_release!(_condition_8, glam_args)
            (__G_T_9_stored_11, _G_T_9, _G_stored_12, G, decomp, degree, frontier, k, remaining, ) = kernel_566f40ecf1da485eb70729b62ee08469(frontier, k, decomp, remaining, __G_T_9_stored_11, _G_T_9, _G_stored_12, G, degree, finch_size(frontier, 0))
            _frontier_stored_10 = glam_dimension_size(frontier, 0)
            _push_pull_cost_13 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
            _push_pull_cost_14 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
            _push_pull_condition_15 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_9_stored_11, _G_T_9, _G_stored_12, _push_pull_condition_15, G, decomp, degree, frontier, k, remaining, ) = kernel_b4714414633043d29776084b84b5a614(_G_T_9, _frontier_stored_10, __G_T_9_stored_11, G, _G_stored_12, decomp, degree, frontier, k, remaining, _push_pull_cost_13, _push_pull_cost_14, _push_pull_condition_15)
            _frontier_stored_10 = glam_release!(_frontier_stored_10, glam_args)
            _push_pull_cost_13 = glam_release!(_push_pull_cost_13, glam_args)
            _push_pull_cost_14 = glam_release!(_push_pull_cost_14, glam_args)
            if _push_pull_condition_15[]
                _push_pull_condition_15 = glam_release!(_push_pull_condition_15, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_9, 0), ))
                (__G_T_9_stored_11, _G_T_9, _G_stored_12, G, decomp, degree, delta, k, remaining, ) = kernel_912017878eea4d70a30eae461adf90cb(frontier, _G_T_9, __G_T_9_stored_11, _G_stored_12, G, decomp, degree, k, remaining, delta, finch_size(frontier, 0), finch_size(_G_T_9, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_15 = glam_release!(_push_pull_condition_15, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_9_stored_11, _G_T_9, _G_stored_12, G, decomp, degree, delta, k, remaining, ) = kernel_694557dc7124449fbada6ed660772135(frontier, G, __G_T_9_stored_11, _G_T_9, _G_stored_12, decomp, degree, k, remaining, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_0 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_9_stored_11, _G_T_9, _G_stored_12, _condition_8, G, decomp, degree, frontier, k, remaining, ) = kernel_72e0bedc7fbf4043b61b5a95cc9942c9(remaining, degree, delta, k, __G_T_9_stored_11, _G_T_9, _G_stored_12, G, decomp, _degree_0, frontier, frontier_count, _condition_8, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            frontier_count = glam_release!(frontier_count, glam_args)
        end
        _condition_8 = glam_release!(_condition_8, glam_args)
        remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_7 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_9_stored_11, _G_T_9, _G_stored_12, _condition_7, G, decomp, degree, k, remaining, ) = kernel_df77b230b194427a8957e292cb2c9fde(k, remaining, __G_T_9_stored_11, _G_T_9, _G_stored_12, G, decomp, degree, remaining_count, _condition_7, finch_size(remaining, 0))
        frontier = glam_release!(frontier, glam_args)
        remaining_count = glam_release!(remaining_count, glam_args)
    end
    _condition_7 = glam_release!(_condition_7, glam_args)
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
