module Glam_multi_source_sssp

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#781 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#782 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#782, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_cec9a0f75c2c4d0cb792ea95514d6f5d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= ifelse(v0[v12,v11],0.0,Inf)
            end
        end
        v3 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v3[] &= (0 <= v1[v14,v13])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v2,v1
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#754 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#765 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#780 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#780, #delta#749, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_d8ca4cd90a43484abecbb9968f5f3d6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v2 .= 0.0
        for v12 = 1:v8
            for v13 = 1:v9
                v2[] += ifelse(!isequal(v0[v13,v12],Inf),abs(v0[v13,v12]),0.0)
            end
        end
        v3 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v3[] += !isequal(v0[v15,v14],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                v5[] <<min>>= v1[v17,v16]
            end
        end
        v6 .= true
        for v18 = 1:v8
            for v19 = 1:v9
                v6[] &= Finch.or(isequal(v0[v19,v18],Inf),!((v4[] <= v0[v19,v18])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 2
# arguments: #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#767 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#766, #condition#772, #delta#749, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_25e6c2fa1170419db286721785cb2080(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#772 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#839 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#840 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#766, #condition#772, #delta#749, #init_arg#839, #init_arg#840, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_7071847313a343e0bce891423a5ce16f(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v7,v4,v5,v0
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#772 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_staged#983 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#817, #bucket#766, #condition#772, #delta#749, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_b00dff64e72c454f85a89aaaa172bc9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v14,v15)
        v7 .= Inf
        for v16 = 1:v8
            for v17 = 1:v9
                if !isequal(v0[v17,v16],Inf)
                    v7[v16,v17] <<Finch.initwrite(Inf)>>= v0[v17,v16]
                end
            end
        end
        v6 .= Inf
        for v18 = 1:v14
            for v19 = 1:v15
                if !isequal(v7[v19,v18],Inf)
                    v6[v19,v18] <<Finch.initwrite(Inf)>>= v7[v19,v18]
                end
            end
        end
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

# block kernel 5
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#772 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#817_stored#819, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #condition#772, #delta#749, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_d8e2e62f3fb4427a935d8c5a7f2e8a38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v18 = 1:v10
            for v19 = 1:v11
                if !isequal(!isequal(v0[v19,v18],Inf),false)
                    v9[v19,v18] <<Finch.initwrite(false)>>= !isequal(v0[v19,v18],Inf)
                end
            end
        end
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 6
# arguments: #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#817_stored#819, #D_frontier#751, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #condition#771, #delta#749, #hi#770, #lo#769, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_5f7bf71b025c4fe9ba9b172582e49aa3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v23)
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v11 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                if !isequal(ifelse(Finch.and((v3[v25,v24] >= v9[]),(v3[v25,v24] < v10[])),v3[v25,v24],Inf),Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v25,v24] >= v9[]),(v3[v25,v24] < v10[])),v3[v25,v24],Inf)
                end
            end
        end
        v12 .= 0
        for v26 = 1:v22
            for v27 = 1:v23
                v12[] += !isequal(v11[v27,v26],Inf)
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v11,v5,v6,v7,v1,v13,v2,v10,v9,v0,v3,v8
    end
end)

# block kernel 7
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#751_prev#783, ##G_T#817_stored#819, #D_frontier#751, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #delta#749, #hi#770, #lo#769, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_1be47252de3b427dba94ec454c409e2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                if !isequal(v0[v26,v25],Inf)
                    v12[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        return v12,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_stored#818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#751_prev#783, ##G_T#817_stored#819, #D_frontier#751, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #delta#749, #hi#770, #lo#769, #push_pull_condition#823, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d906a148c1f9435384ce0c0be1395b9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v6,v3,v0,v1,v7,v5,v8,v9,v10,v11,v16,v12,v13,v4
    end
end)

# block kernel 9
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1202 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#751_prev#783, ##G_T#817_stored#819, #D_reached#752, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #delta#749, #hi#770, #lo#769, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_96f3d58deb894ed29117cbbb6c68a060(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v17
                v14 .= Inf
                for v31 = 1:v16
                    v14[] <<min>>= (v0[Finch.follow(v31),v29] + v1[v31,v30])
                end
                if !isequal(v14[],Inf)
                    v13[v30,v29] <<min>>= v14[]
                end
            end
        end
        return v2,v3,v13,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 10
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#751_prev#783, ##G_T#817_stored#819, #D_reached#752, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #delta#749, #hi#770, #lo#769, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_964636a51ec3409c8fd3856002ed750b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v0[v29,v28] + v1[v30,v29]),Inf)
                            v13[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        return v2,v3,v13,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 11
# arguments: #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#751_prev#783, ##G_T#817_stored#819, #D_frontier#751, #D_reached#752, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #condition#771, #delta#749, #hi#770, #lo#769, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_b05b7e9060ff41f3a6ea54851e8914f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v29)
        v13 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                if !isequal(ifelse(Finch.and(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),!isequal(min(v0[v31,v30],v3[v31,v30]),v3[v31,v30])),v0[v31,v30],Inf),Inf)
                    v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),!isequal(min(v0[v31,v30],v3[v31,v30]),v3[v31,v30])),v0[v31,v30],Inf)
                end
            end
        end
        for v32 = 1:v16
            for v33 = 1:v17
                v3[v33,v32] <<min>>= v0[v33,v32]
            end
        end
        v14 .= 0
        for v34 = 1:v28
            for v35 = 1:v29
                v14[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v13,v0,v6,v7,v8,v9,v15,v10,v2,v1,v11,v3,v12
    end
end)

# block kernel 12
# arguments: ##D_frontier#751_prev#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#784 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#752_new#791 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#752_merged#792 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#768 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#751_prev#783, ##G_T#817_stored#819, #D_frontier#751, #D_reached#752, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #condition#771, #delta#749, #hi#770, #lo#769, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v25 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_2f1f7472cdb6433eb5ec99a759b6e944(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v34,v35,v36,v37,v40,v41)
        v14 .= false
        for v42 = 1:v20
            for v43 = 1:v21
                if !isequal(!isequal(v0[v43,v42],v1[v43,v42]),false)
                    v14[v43,v42] <<Finch.initwrite(false)>>= !isequal(v0[v43,v42],v1[v43,v42])
                end
            end
        end
        for v44 = 1:v34
            for v45 = 1:v35
                if v14[v45,v44]
                    v0[v45,v44] := v1[v45,v44]
                end
            end
        end
        v15 .= false
        for v46 = 1:v34
            for v47 = 1:v35
                if !isequal(v14[v47,v46],false)
                    for v48 = 1:v25
                        if !isequal(Finch.and(v14[v47,v46],v2[v48,v47]),false)
                            v15[v48,v46] |= Finch.and(v14[v47,v46],v2[v48,v47])
                        end
                    end
                end
            end
        end
        v16 .= Inf
        for v49 = 1:v36
            for v50 = 1:v23
                if !isequal(v1[v50,v49],Inf)
                    for v51 = 1:v37
                        if !isequal((ifelse(v15[Finch.follow(v51),v49],0,Inf) + v1[v50,v49] + v3[v51,v50]),Inf)
                            v16[v51,v49] <<min>>= (ifelse(v15[Finch.follow(v51),v49],0,Inf) + v1[v50,v49] + v3[v51,v50])
                        end
                    end
                end
            end
        end
        v17 .= Inf
        for v52 = 1:v36
            for v53 = 1:v37
                if !isequal(ifelse(v15[v53,v52],v16[v53,v52],v4[v53,v52]),Inf)
                    v17[v53,v52] <<Finch.initwrite(Inf)>>= ifelse(v15[v53,v52],v16[v53,v52],v4[v53,v52])
                end
            end
        end
        v1 .= Inf
        for v54 = 1:v40
            for v55 = 1:v41
                if !isequal(ifelse(Finch.and(Finch.and((v17[v55,v54] >= v5[]),(v17[v55,v54] < v6[])),!isequal(min(v17[v55,v54],v7[v55,v54]),v7[v55,v54])),v17[v55,v54],Inf),Inf)
                    v1[v55,v54] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v17[v55,v54] >= v5[]),(v17[v55,v54] < v6[])),!isequal(min(v17[v55,v54],v7[v55,v54]),v7[v55,v54])),v17[v55,v54],Inf)
                end
            end
        end
        for v56 = 1:v40
            for v57 = 1:v41
                v7[v57,v56] <<min>>= v17[v57,v56]
            end
        end
        v18 .= 0
        for v58 = 1:v22
            for v59 = 1:v23
                v18[] += !isequal(v1[v59,v58],Inf)
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v0,v8,v1,v17,v9,v2,v10,v11,v19,v12,v6,v5,v13,v7,v3
    end
end)

# block kernel 13
# arguments: #bucket#766 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#817_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#793 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#767 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#817_stored#819, #G_T#817, #G_nonfill#793, #G_stored#820, #bucket#766, #condition#772, #delta#749, #start#750, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_6c688e7b27c84b39a2e453fa1132d5cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v9 .= 0
        for v19 = 1:v11
            for v20 = 1:v12
                v9[] += Finch.and((v1[v20,v19] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v20,v19],Inf))
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v4,v5,v6,v7,v0,v10,v3,v2,v1,v8
    end
end)

# block kernel 14
# arguments: #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#774 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#762, #G_L#759, #bucket#773, #condition#779, #delta#749, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_f9a5034036a04327beabb265abf86e46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf),Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf)
                end
            end
        end
        v5 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf),Inf)
                    v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf)
                end
            end
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 0
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 15
# arguments: #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#775 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#751, #G_H#762, #G_L#759, #bucket#773, #condition#778, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1d714e893a0248679c394c7c3946ef66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                if !isequal(ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf),Inf)
                    v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
                end
            end
        end
        v9 .= 0
        for v21 = 1:v17
            for v22 = 1:v18
                v9[] += !isequal(v8[v22,v21],Inf)
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v5,v1,v10,v2,v7,v6,v0,v3
    end
end)

# block kernel 16
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#775 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#778 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#759_nonfill#809 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#751_prev#785, ##G_L#759_nonfill#809, #D_frontier#751, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#778, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_e073cf3272314459a1e8d9c3562f0f7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v23,v24,v25)
        v10 .= Inf
        for v28 = 1:v22
            for v29 = 1:v23
                if !isequal(v9[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v9[v29,v28] + v1[v30,v29]),Inf)
                            v10[v30,v28] <<min>>= (v9[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v31 = 1:v24
            for v32 = 1:v25
                if !isequal(ifelse(Finch.and(Finch.and((v10[v32,v31] >= v2[]),(v10[v32,v31] < v3[])),!isequal(min(v10[v32,v31],v4[v32,v31]),v4[v32,v31])),v10[v32,v31],Inf),Inf)
                    v0[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v32,v31] >= v2[]),(v10[v32,v31] < v3[])),!isequal(min(v10[v32,v31],v4[v32,v31]),v4[v32,v31])),v10[v32,v31],Inf)
                end
            end
        end
        for v33 = 1:v24
            for v34 = 1:v25
                v4[v34,v33] <<min>>= v10[v34,v33]
            end
        end
        v11 .= 0
        for v35 = 1:v14
            for v36 = 1:v15
                v11[] += !isequal(v0[v36,v35],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= false
        for v37 = 1:v16
            for v38 = 1:v17
                if !isequal(!isequal(v1[v38,v37],Inf),false)
                    v13[v38,v37] <<Finch.initwrite(false)>>= !isequal(v1[v38,v37],Inf)
                end
            end
        end
        return v9,v13,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 17
# arguments: ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#809 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#786 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#752_new#807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#752_merged#808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#775 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#751_prev#785, ##G_L#759_nonfill#809, #D_frontier#751, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#778, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v23 = 1
        v32 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_d308a9f3c9c4410fb6f4f7cae066c0fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v32,v33,v34,v35,v38,v39)
        v12 .= false
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(!isequal(v0[v41,v40],v1[v41,v40]),false)
                    v12[v41,v40] <<Finch.initwrite(false)>>= !isequal(v0[v41,v40],v1[v41,v40])
                end
            end
        end
        for v42 = 1:v32
            for v43 = 1:v33
                if v12[v43,v42]
                    v0[v43,v42] := v1[v43,v42]
                end
            end
        end
        v13 .= false
        for v44 = 1:v32
            for v45 = 1:v33
                if !isequal(v12[v45,v44],false)
                    for v46 = 1:v23
                        if !isequal(Finch.and(v12[v45,v44],v2[v46,v45]),false)
                            v13[v46,v44] |= Finch.and(v12[v45,v44],v2[v46,v45])
                        end
                    end
                end
            end
        end
        v14 .= Inf
        for v47 = 1:v34
            for v48 = 1:v21
                if !isequal(v1[v48,v47],Inf)
                    for v49 = 1:v35
                        if !isequal((ifelse(v13[Finch.follow(v49),v47],0,Inf) + v1[v48,v47] + v3[v49,v48]),Inf)
                            v14[v49,v47] <<min>>= (ifelse(v13[Finch.follow(v49),v47],0,Inf) + v1[v48,v47] + v3[v49,v48])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v50 = 1:v34
            for v51 = 1:v35
                if !isequal(ifelse(v13[v51,v50],v14[v51,v50],v4[v51,v50]),Inf)
                    v15[v51,v50] <<Finch.initwrite(Inf)>>= ifelse(v13[v51,v50],v14[v51,v50],v4[v51,v50])
                end
            end
        end
        v1 .= Inf
        for v52 = 1:v38
            for v53 = 1:v39
                if !isequal(ifelse(Finch.and(Finch.and((v15[v53,v52] >= v5[]),(v15[v53,v52] < v6[])),!isequal(min(v15[v53,v52],v7[v53,v52]),v7[v53,v52])),v15[v53,v52],Inf),Inf)
                    v1[v53,v52] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v15[v53,v52] >= v5[]),(v15[v53,v52] < v6[])),!isequal(min(v15[v53,v52],v7[v53,v52]),v7[v53,v52])),v15[v53,v52],Inf)
                end
            end
        end
        for v54 = 1:v38
            for v55 = 1:v39
                v7[v55,v54] <<min>>= v15[v55,v54]
            end
        end
        v16 .= 0
        for v56 = 1:v20
            for v57 = 1:v21
                v16[] += !isequal(v1[v57,v56],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v0,v2,v1,v15,v8,v3,v9,v17,v10,v6,v5,v11,v7
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#774 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#751_prev#787, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#779, #delta#749, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_da81b67125eb46c6ba5e509040eb966a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf),Inf)
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                if !isequal(v8[v25,v24],Inf)
                    for v26 = 1:v15
                        if !isequal((v8[v25,v24] + v3[v26,v25]),Inf)
                            v9[v26,v24] <<min>>= (v8[v25,v24] + v3[v26,v25])
                        end
                    end
                end
            end
        end
        for v27 = 1:v20
            for v28 = 1:v21
                v0[v28,v27] <<min>>= v9[v28,v27]
            end
        end
        v4[] += 1
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += Finch.and((v0[v30,v29] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v30,v29],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 19
# arguments: #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#842 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#843 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#751_prev#787, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#779, #delta#749, #init_arg#842, #init_arg#843, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_fade739810414fed88d5f1722da751f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v6,v9,v10,v7,v8
    end
end)

# block kernel 20
# arguments: #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_staged#1665 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#751_prev#787, ##G_L#759_T#824, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#779, #delta#749, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_5b0f6528ba124e1ea34a8a6e06799916(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v24)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v10[v25,v26] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        v9 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v10[v28,v27],Inf)
                    v9[v28,v27] <<Finch.initwrite(Inf)>>= v10[v28,v27]
                end
            end
        end
        return v1,v9,v2,v3,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 21
# arguments: #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#779, #delta#749, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_35d9c064c6c24e8d8d46e212c361cecb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v12 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(!isequal(v0[v31,v30],Inf),false)
                    v12[v31,v30] <<Finch.initwrite(false)>>= !isequal(v0[v31,v30],Inf)
                end
            end
        end
        v13 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(!isequal(v1[v33,v32],Inf),false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= !isequal(v1[v33,v32],Inf)
                end
            end
        end
        return v2,v3,v12,v4,v13,v5,v6,v0,v1,v7,v8,v9,v10,v11
    end
end)

# block kernel 22
# arguments: #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#775 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_frontier#751, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#778, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_89ced0e36c9747acbc5831ab4c73c22f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                if !isequal(ifelse(Finch.and((v3[v37,v36] >= v13[]),(v3[v37,v36] < v14[])),v3[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v37,v36] >= v13[]),(v3[v37,v36] < v14[])),v3[v37,v36],Inf)
                end
            end
        end
        v16 .= 0
        for v38 = 1:v34
            for v39 = 1:v35
                v16[] += !isequal(v15[v39,v38],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v1,v17,v2,v14,v13,v0,v3
    end
end)

# block kernel 23
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#785, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_frontier#751, #G_H#762, #G_L#759, #bucket#773, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9f1afdcb07f44f4c9a937ed7e5ddee14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 24
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_stored#825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#785, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_frontier#751, #G_H#762, #G_L#759, #bucket#773, #delta#749, #hi#777, #lo#776, #push_pull_condition#830, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2711b1e3890a45a5b57f42c75dfac23e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v3,v6,v7,v8,v1,v9,v5,v0,v10,v4,v11,v12,v13,v14,v19,v15,v16
    end
end)

# block kernel 25
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2010 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#785, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_9f22adc5845f4e0d9bc8e122a7717ef8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= Inf
        for v38 = 1:v18
            for v39 = 1:v20
                v17 .= Inf
                for v40 = 1:v19
                    v17[] <<min>>= (v0[Finch.follow(v40),v38] + v1[v40,v39])
                end
                if !isequal(v17[],Inf)
                    v16[v39,v38] <<min>>= v17[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v16,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 26
# arguments: #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#785, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_23def42a25df4a0daba29e81ed199a03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    for v39 = 1:v20
                        if !isequal((v0[v38,v37] + v1[v39,v38]),Inf)
                            v16[v39,v37] <<min>>= (v0[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v16,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 27
# arguments: #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#775 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#785, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_frontier#751, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#778, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_24ff54ac134744f88f74bf9568147717(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v16 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                if !isequal(ifelse(Finch.and(Finch.and((v0[v40,v39] >= v1[]),(v0[v40,v39] < v2[])),!isequal(min(v0[v40,v39],v3[v40,v39]),v3[v40,v39])),v0[v40,v39],Inf),Inf)
                    v16[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v40,v39] >= v1[]),(v0[v40,v39] < v2[])),!isequal(min(v0[v40,v39],v3[v40,v39]),v3[v40,v39])),v0[v40,v39],Inf)
                end
            end
        end
        for v41 = 1:v19
            for v42 = 1:v20
                v3[v42,v41] <<min>>= v0[v42,v41]
            end
        end
        v17 .= 0
        for v43 = 1:v37
            for v44 = 1:v38
                v17[] += !isequal(v16[v44,v43],Inf)
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v16,v0,v11,v12,v13,v18,v14,v2,v1,v15,v3
    end
end)

# block kernel 28
# arguments: ##D_frontier#751_prev#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#786 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#800 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#752_new#797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#752_merged#798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#775 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#785, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_frontier#751, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#778, #delta#749, #hi#777, #lo#776, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v28 = 1
        v43 = 1
        v44 = 1
        v45 = 1
        v46 = 1
        v49 = 1
        v50 = 1
    Finch.@finch_kernel function kernel_1ec532b327e34049b75cd975189a4a49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28,v43,v44,v45,v46,v49,v50)
        v17 .= false
        for v51 = 1:v23
            for v52 = 1:v24
                if !isequal(!isequal(v0[v52,v51],v1[v52,v51]),false)
                    v17[v52,v51] <<Finch.initwrite(false)>>= !isequal(v0[v52,v51],v1[v52,v51])
                end
            end
        end
        for v53 = 1:v43
            for v54 = 1:v44
                if v17[v54,v53]
                    v0[v54,v53] := v1[v54,v53]
                end
            end
        end
        v18 .= false
        for v55 = 1:v43
            for v56 = 1:v44
                if !isequal(v17[v56,v55],false)
                    for v57 = 1:v28
                        if !isequal(Finch.and(v17[v56,v55],v2[v57,v56]),false)
                            v18[v57,v55] |= Finch.and(v17[v56,v55],v2[v57,v56])
                        end
                    end
                end
            end
        end
        v19 .= Inf
        for v58 = 1:v45
            for v59 = 1:v26
                if !isequal(v1[v59,v58],Inf)
                    for v60 = 1:v46
                        if !isequal((ifelse(v18[Finch.follow(v60),v58],0,Inf) + v1[v59,v58] + v3[v60,v59]),Inf)
                            v19[v60,v58] <<min>>= (ifelse(v18[Finch.follow(v60),v58],0,Inf) + v1[v59,v58] + v3[v60,v59])
                        end
                    end
                end
            end
        end
        v20 .= Inf
        for v61 = 1:v45
            for v62 = 1:v46
                if !isequal(ifelse(v18[v62,v61],v19[v62,v61],v4[v62,v61]),Inf)
                    v20[v62,v61] <<Finch.initwrite(Inf)>>= ifelse(v18[v62,v61],v19[v62,v61],v4[v62,v61])
                end
            end
        end
        v1 .= Inf
        for v63 = 1:v49
            for v64 = 1:v50
                if !isequal(ifelse(Finch.and(Finch.and((v20[v64,v63] >= v5[]),(v20[v64,v63] < v6[])),!isequal(min(v20[v64,v63],v7[v64,v63]),v7[v64,v63])),v20[v64,v63],Inf),Inf)
                    v1[v64,v63] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v20[v64,v63] >= v5[]),(v20[v64,v63] < v6[])),!isequal(min(v20[v64,v63],v7[v64,v63]),v7[v64,v63])),v20[v64,v63],Inf)
                end
            end
        end
        for v65 = 1:v49
            for v66 = 1:v50
                v7[v66,v65] <<min>>= v20[v66,v65]
            end
        end
        v21 .= 0
        for v67 = 1:v25
            for v68 = 1:v26
                v21[] += !isequal(v1[v68,v67],Inf)
            end
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > 0)
        return v8,v0,v9,v10,v11,v2,v12,v1,v20,v13,v3,v14,v22,v15,v6,v5,v16,v7
    end
end)

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#751_prev#787 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#762_nonfill#805 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#762 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#773 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#750 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#759_T#824_stored#826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#759_T#824 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#759_nonfill#799 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#759_stored#827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#759 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#751 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#752_new#803 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#752_merged#804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#774 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#759_T#824_stored#826, ##D_frontier#751_prev#787, ##G_H#762_nonfill#805, ##G_L#759_T#824, ##G_L#759_nonfill#799, ##G_L#759_stored#827, #D_reached#752, #G_H#762, #G_L#759, #bucket#773, #condition#779, #delta#749, #start#750, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v27 = 1
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v46 = 1
        v47 = 1
    Finch.@finch_kernel function kernel_aa3f1ffb24fb4e4da214a332b7492778(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27,v39,v40,v41,v42,v43,v46,v47)
        v15 .= Inf
        for v48 = 1:v22
            for v49 = 1:v23
                if !isequal(ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf),Inf)
                    v15[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf)
                end
            end
        end
        v16 .= false
        for v50 = 1:v24
            for v51 = 1:v25
                if !isequal(!isequal(v3[v51,v50],v15[v51,v50]),false)
                    v16[v51,v50] <<Finch.initwrite(false)>>= !isequal(v3[v51,v50],v15[v51,v50])
                end
            end
        end
        for v52 = 1:v40
            for v53 = 1:v41
                if v16[v53,v52]
                    v3[v53,v52] := v15[v53,v52]
                end
            end
        end
        v17 .= false
        for v54 = 1:v40
            for v55 = 1:v41
                if !isequal(v16[v55,v54],false)
                    for v56 = 1:v27
                        if !isequal(Finch.and(v16[v55,v54],v4[v56,v55]),false)
                            v17[v56,v54] |= Finch.and(v16[v55,v54],v4[v56,v55])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v57 = 1:v42
            for v58 = 1:v39
                if !isequal(v15[v58,v57],Inf)
                    for v59 = 1:v43
                        if !isequal((ifelse(v17[Finch.follow(v59),v57],0,Inf) + v15[v58,v57] + v5[v59,v58]),Inf)
                            v18[v59,v57] <<min>>= (ifelse(v17[Finch.follow(v59),v57],0,Inf) + v15[v58,v57] + v5[v59,v58])
                        end
                    end
                end
            end
        end
        v19 .= Inf
        for v60 = 1:v42
            for v61 = 1:v43
                if !isequal(ifelse(v17[v61,v60],v18[v61,v60],v6[v61,v60]),Inf)
                    v19[v61,v60] <<Finch.initwrite(Inf)>>= ifelse(v17[v61,v60],v18[v61,v60],v6[v61,v60])
                end
            end
        end
        for v62 = 1:v46
            for v63 = 1:v47
                v0[v63,v62] <<min>>= v19[v63,v62]
            end
        end
        v7[] += 1
        v20 .= 0
        for v64 = 1:v22
            for v65 = 1:v23
                v20[] += Finch.and((v0[v65,v64] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v65,v64],Inf))
            end
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v10,v3,v4,v11,v12,v13,v19,v5,v14,v7,v21,v9,v8,v0
    end
end)

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#853 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#854 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#853, #init_arg#854, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1b404800707e48aebdb45de5bb231b29(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 31
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#851, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e861be99f8b3437dbd54c58aebb943ef(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 32
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#789, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = 1
        v5 = 1
        v7 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_b39bcd8430314dd3bb154a6228435170(v0,v1,v2,v3,v4,v5,v7,v10,v11)
        v2 .= Inf
        for v12 = 1:v4
            for v13 = 1:v5
                v2[v13,v12] <<Finch.initwrite(Inf)>>= v0[v13,v12]
            end
        end
        v3 .= Inf
        for v14 = 1:v4
            for v15 = 1:v5
                if !isequal(v0[v15,v14],Inf)
                    for v16 = 1:v7
                        v3[v16,v14] <<min>>= (v0[v15,v14] + v1[v16,v15])
                    end
                end
            end
        end
        for v17 = 1:v10
            for v18 = 1:v11
                v0[v18,v17] <<min>>= v3[v18,v17]
            end
        end
        return v2,v0,v1
    end
end)

# block kernel 33
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#845 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#846 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#789, #init_arg#845, #init_arg#846, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_cbeaff7ca947463ba8f56bc395b03182(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v3,v4,v2,v0
    end
end)

# block kernel 34
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#831_staged#2332 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#789, #G_T#831, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = 1
        v6 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_f5e52e631c044851b53f9916fb84b965(v0,v1,v2,v3,v4,v5,v6,v13,v14)
        v4 .= Inf
        for v15 = 1:v5
            for v16 = 1:v6
                if !isequal(v0[v16,v15],Inf)
                    v4[v15,v16] <<Finch.initwrite(Inf)>>= v0[v16,v15]
                end
            end
        end
        v3 .= Inf
        for v17 = 1:v13
            for v18 = 1:v14
                if !isequal(v4[v18,v17],Inf)
                    v3[v18,v17] <<Finch.initwrite(Inf)>>= v4[v18,v17]
                end
            end
        end
        return v1,v3,v2,v0
    end
end)

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#849 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#850 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#831_stored#833, #D_prev#789, #G_T#831, #G_stored#834, #init_arg#849, #init_arg#850, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_ed7673b82e7544d39dd5afdb322dbf1e(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v6,v7,v0,v5
    end
end)

# block kernel 36
# arguments: ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#831_stored#833, #D_prev#789, #G_T#831, #G_stored#834, #changed#847, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aba9f2f22732409bba8782eeaa2fdea0(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v6,v4,v5
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#790 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#831_stored#833, #D_prev#789, #D_prev#848, #G_T#831, #G_stored#834, #active#790, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f21668b314164be9bda04f8a6e6f6125(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v18,v19)
        v6 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v6[v21,v20] <<Finch.initwrite(Inf)>>= v0[v21,v20]
            end
        end
        v7 .= Inf
        for v22 = 1:v10
            for v23 = 1:v11
                if !isequal(ifelse(!isequal(v1[v23,v22],v0[v23,v22]),v0[v23,v22],Inf),Inf)
                    v7[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v23,v22],v0[v23,v22]),v0[v23,v22],Inf)
                end
            end
        end
        for v24 = 1:v18
            for v25 = 1:v19
                if !isequal(v7[v25,v24],Inf)
                    v1[v25,v24] := v0[v25,v24]
                end
            end
        end
        return v2,v1,v6,v3,v4,v7,v0,v5
    end
end)

# block kernel 38
# arguments: #active#790 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#790_stored#832 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#831_stored#833, #D_prev#789, #D_prev#848, #G_T#831, #G_stored#834, #active#790, #push_pull_condition#837, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_70027773e10c4bce91d0abd1b22b173f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v9[] <= v10[])
        return v3,v6,v7,v1,v5,v0,v11,v8,v4
    end
end)

# block kernel 39
# arguments: #active#790 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2473 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#831_stored#833, #D_prev#789, #D_prev#848, #G_T#831, #G_stored#834, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.ShortCircuitScalar{Inf, Float64}()
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_54da495e641a441981ea0a49b17093ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v12
                v9 .= Inf
                for v26 = 1:v11
                    v9[] <<min>>= (v0[Finch.follow(v26),v24] + v1[v26,v25])
                end
                v8[v25,v24] <<min>>= v9[]
            end
        end
        return v2,v3,v4,v1,v5,v6,v8,v7
    end
end)

# block kernel 40
# arguments: #active#790 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#831_stored#833, #D_prev#789, #D_prev#848, #G_T#831, #G_stored#834, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = 1
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_08f8e97b0b574b4a9b64177fc3b0b04a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                if !isequal(v0[v24,v23],Inf)
                    for v25 = 1:v12
                        v8[v25,v23] <<min>>= (v0[v24,v23] + v1[v25,v24])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#848 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#831_stored#833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#789 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#831 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#847 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#831_stored#833, #D_prev#789, #G_T#831, #G_stored#834, #changed#847, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_0ed7af60fb7d4b679191b006d8de75f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v21 = 1:v11
            for v22 = 1:v12
                v0[v22,v21] <<min>>= v1[v22,v21]
            end
        end
        v8 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                v8[] |= !isequal(v0[v24,v23],v2[v24,v23])
            end
        end
        return v3,v4,v5,v6,v8,v0,v7
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, fill(Bool(true), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_781, _condition_782, _total_753, _count_754, _delta_749, _start_750, _ok_765, _condition_780, _bucket_766, _remaining_767, _condition_772, __G_T_817_found_838, _G_T_817, _init_arg_839, _init_arg_840, __G_T_817_staged_983, _G_stored_820, __G_T_817_stored_819, _G_nonfill_793, _lo_769, _hi_770, _D_frontier_751, _count_768, _condition_771, __D_frontier_751_prev_783, __D_frontier_751_stored_818, _push_pull_cost_821, _push_pull_cost_822, _push_pull_condition_823, _D_reached_752, _short_circuit_1202, _active_784, _active_result_794, __D_reached_752_new_791, __D_reached_752_merged_792, _G_L_759, _G_H_762, _bucket_773, _remaining_774, _condition_779, _lo_776, _hi_777, _count_775, _condition_778, __D_frontier_751_prev_785, __G_L_759_nonfill_809, _active_786, _active_result_810, __D_reached_752_new_807, __D_reached_752_merged_808, __D_frontier_751_prev_787, ___G_L_759_T_824_found_841, __G_L_759_T_824, _init_arg_842, _init_arg_843, ___G_L_759_T_824_staged_1665, __G_L_759_stored_827, ___G_L_759_T_824_stored_826, __G_H_762_nonfill_805, __G_L_759_nonfill_799, __D_frontier_751_stored_825, _push_pull_cost_828, _push_pull_cost_829, _push_pull_condition_830, _short_circuit_2010, _active_result_800, __D_reached_752_new_797, __D_reached_752_merged_798, _active_788, _active_result_806, __D_reached_752_new_803, __D_reached_752_merged_804, _init_arg_853, _init_arg_854, _changed_851, _D_prev_789, D_new, __G_T_831_found_844, _G_T_831, _init_arg_845, _init_arg_846, __G_T_831_staged_2332, _G_stored_834, __G_T_831_stored_833, _init_arg_849, _init_arg_850, _changed_847, _D_prev_848, _active_790, __active_790_stored_832, _push_pull_cost_835, _push_pull_cost_836, _push_pull_condition_837, _short_circuit_2473
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_782 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_782, D, G, ) = kernel_cec9a0f75c2c4d0cb792ea95514d6f5d(S, G, D, _ok_781, _condition_782, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_781 = glam_release!(_ok_781, glam_args)
    if _condition_782[]
        _condition_782 = glam_release!(_condition_782, glam_args)
        _total_753 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_754 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_749 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _ok_765 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_780 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_780, _delta_749, _start_750, D, G, ) = kernel_d8ca4cd90a43484abecbb9968f5f3d6d(G, D, _total_753, _count_754, _delta_749, _start_750, _ok_765, _condition_780, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_754 = glam_release!(_count_754, glam_args)
        _ok_765 = glam_release!(_ok_765, glam_args)
        _total_753 = glam_release!(_total_753, glam_args)
        if _condition_780[]
            _condition_780 = glam_release!(_condition_780, glam_args)
            _bucket_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_767 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_772 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_766, _condition_772, _delta_749, _start_750, D, G, ) = kernel_25e6c2fa1170419db286721785cb2080(_delta_749, _start_750, D, G, _bucket_766, _remaining_767, _condition_772)
            _remaining_767 = glam_release!(_remaining_767, glam_args)
            __G_T_817_found_838 = glam_has_transpose(G, (1, 0,))
            if __G_T_817_found_838[]
                __G_T_817_found_838 = glam_release!(__G_T_817_found_838, glam_args)
                _G_T_817 = glam_transpose(G, (1, 0,))
            else
                __G_T_817_found_838 = glam_release!(__G_T_817_found_838, glam_args)
                _init_arg_839 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_840 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (_bucket_766, _condition_772, _delta_749, _init_arg_839, _init_arg_840, _start_750, D, G, ) = kernel_7071847313a343e0bce891423a5ce16f(G, _bucket_766, _condition_772, _delta_749, _start_750, D, _init_arg_839, _init_arg_840)
                _init_arg_839 = glam_release!(_init_arg_839, glam_args)
                _init_arg_840 = glam_release!(_init_arg_840, glam_args)
                _G_T_817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_817_staged_983 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_817, _bucket_766, _condition_772, _delta_749, _start_750, D, G, ) = kernel_b00dff64e72c454f85a89aaaa172bc9a(G, _bucket_766, _condition_772, _delta_749, _start_750, D, _G_T_817, __G_T_817_staged_983, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_817_staged_983, 0), finch_size(__G_T_817_staged_983, 1))
                __G_T_817_staged_983 = glam_release!(__G_T_817_staged_983, glam_args)
            end
            _G_stored_820 = glam_dimension_size(G, 1)
            __G_T_817_stored_819 = glam_dimension_size(_G_T_817, 1)
            _G_nonfill_793 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _condition_772, _delta_749, _start_750, D, G, ) = kernel_d8e2e62f3fb4427a935d8c5a7f2e8a38(G, __G_T_817_stored_819, _G_T_817, _G_stored_820, _bucket_766, _condition_772, _delta_749, _start_750, D, _G_nonfill_793, finch_size(G, 0), finch_size(G, 1))
            while _condition_772[]
                _condition_772 = glam_release!(_condition_772, glam_args)
                _lo_769 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_770 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_768 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_817_stored_819, _D_frontier_751, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _condition_771, _delta_749, _hi_770, _lo_769, _start_750, D, G, ) = kernel_5f7bf71b025c4fe9ba9b172582e49aa3(_start_750, _bucket_766, _delta_749, D, __G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, G, _lo_769, _hi_770, _D_frontier_751, _count_768, _condition_771, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                _count_768 = glam_release!(_count_768, glam_args)
                while _condition_771[]
                    _condition_771 = glam_release!(_condition_771, glam_args)
                    __D_frontier_751_prev_783 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), ))
                    (__D_frontier_751_prev_783, __G_T_817_stored_819, _D_frontier_751, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, G, ) = kernel_1be47252de3b427dba94ec454c409e2d(_D_frontier_751, __G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, G, __D_frontier_751_prev_783, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                    __D_frontier_751_stored_818 = glam_dimension_size(_D_frontier_751, 1)
                    _push_pull_cost_821 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_822 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_823 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_751_prev_783, __G_T_817_stored_819, _D_frontier_751, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _push_pull_condition_823, _start_750, D, G, ) = kernel_d906a148c1f9435384ce0c0be1395b9e(_D_frontier_751, _G_T_817, __D_frontier_751_stored_818, __G_T_817_stored_819, G, _G_stored_820, __D_frontier_751_prev_783, _G_nonfill_793, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, _push_pull_cost_821, _push_pull_cost_822, _push_pull_condition_823)
                    __D_frontier_751_stored_818 = glam_release!(__D_frontier_751_stored_818, glam_args)
                    _push_pull_cost_821 = glam_release!(_push_pull_cost_821, glam_args)
                    _push_pull_cost_822 = glam_release!(_push_pull_cost_822, glam_args)
                    if _push_pull_condition_823[]
                        _push_pull_condition_823 = glam_release!(_push_pull_condition_823, glam_args)
                        _D_reached_752 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(_G_T_817, 0), ))
                        _short_circuit_1202 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_751_prev_783, __G_T_817_stored_819, _D_reached_752, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, G, ) = kernel_96f3d58deb894ed29117cbbb6c68a060(_D_frontier_751, _G_T_817, __D_frontier_751_prev_783, __G_T_817_stored_819, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, G, _D_reached_752, _short_circuit_1202, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(_G_T_817, 0))
                        _D_frontier_751 = glam_release!(_D_frontier_751, glam_args)
                        _short_circuit_1202 = glam_release!(_short_circuit_1202, glam_args)
                    else
                        _push_pull_condition_823 = glam_release!(_push_pull_condition_823, glam_args)
                        _D_reached_752 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(G, 1), ))
                        (__D_frontier_751_prev_783, __G_T_817_stored_819, _D_reached_752, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, G, ) = kernel_964636a51ec3409c8fd3856002ed750b(_D_frontier_751, G, __D_frontier_751_prev_783, __G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _hi_770, _lo_769, _start_750, D, _D_reached_752, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(G, 1))
                        _D_frontier_751 = glam_release!(_D_frontier_751, glam_args)
                    end
                    _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_752, 0), finch_size(_D_reached_752, 1), ))
                    _count_768 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_751_prev_783, __G_T_817_stored_819, _D_frontier_751, _D_reached_752, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _condition_771, _delta_749, _hi_770, _lo_769, _start_750, D, G, ) = kernel_b05b7e9060ff41f3a6ea54851e8914f8(_D_reached_752, _lo_769, _hi_770, D, __D_frontier_751_prev_783, __G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _delta_749, _start_750, G, _D_frontier_751, _count_768, _condition_771, finch_size(_D_reached_752, 0), finch_size(_D_reached_752, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                    _count_768 = glam_release!(_count_768, glam_args)
                    while _condition_771[]
                        _condition_771 = glam_release!(_condition_771, glam_args)
                        _active_784 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_751_prev_783, 0), finch_size(__D_frontier_751_prev_783, 1), ))
                        _active_result_794 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_751_prev_783, 0), finch_size(__D_frontier_751_prev_783, 1), ))
                        __D_reached_752_new_791 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_751_prev_783, 0), finch_size(__D_frontier_751_prev_783, 1), ))
                        __D_reached_752_merged_792 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_751_prev_783, 0), finch_size(__D_frontier_751_prev_783, 1), ))
                        _count_768 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_752, glam_args)
                        (__D_frontier_751_prev_783, __G_T_817_stored_819, _D_frontier_751, _D_reached_752, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _condition_771, _delta_749, _hi_770, _lo_769, _start_750, D, G, ) = kernel_2f1f7472cdb6433eb5ec99a759b6e944(__D_frontier_751_prev_783, _D_frontier_751, _G_nonfill_793, G, _D_reached_752, _lo_769, _hi_770, D, __G_T_817_stored_819, _G_T_817, _G_stored_820, _bucket_766, _delta_749, _start_750, _active_784, _active_result_794, __D_reached_752_new_791, __D_reached_752_merged_792, _count_768, _condition_771, finch_size(__D_frontier_751_prev_783, 0), finch_size(__D_frontier_751_prev_783, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(_G_nonfill_793, 1), finch_size(_active_784, 0), finch_size(_active_784, 1), finch_size(_active_result_794, 0), finch_size(_active_result_794, 1), finch_size(__D_reached_752_merged_792, 0), finch_size(__D_reached_752_merged_792, 1))
                        __D_reached_752_new_791 = glam_release!(__D_reached_752_new_791, glam_args)
                        _active_784 = glam_release!(_active_784, glam_args)
                        _active_result_794 = glam_release!(_active_result_794, glam_args)
                        _count_768 = glam_release!(_count_768, glam_args)
                    end
                    _condition_771 = glam_release!(_condition_771, glam_args)
                    break
                end
                _condition_771 = glam_release!(_condition_771, glam_args)
                _remaining_767 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_772 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, _bucket_766, _condition_772, _delta_749, _start_750, D, G, ) = kernel_6c688e7b27c84b39a2e453fa1132d5cd(_bucket_766, D, _start_750, _delta_749, __G_T_817_stored_819, _G_T_817, _G_nonfill_793, _G_stored_820, G, _remaining_767, _condition_772, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_751 = glam_release!(_D_frontier_751, glam_args)
                _hi_770 = glam_release!(_hi_770, glam_args)
                _lo_769 = glam_release!(_lo_769, glam_args)
                _remaining_767 = glam_release!(_remaining_767, glam_args)
            end
            _condition_772 = glam_release!(_condition_772, glam_args)
            __G_T_817_stored_819 = glam_release!(__G_T_817_stored_819, glam_args)
            _G_T_817 = glam_release!(_G_T_817, glam_args)
            _G_nonfill_793 = glam_release!(_G_nonfill_793, glam_args)
            _G_stored_820 = glam_release!(_G_stored_820, glam_args)
            _bucket_766 = glam_release!(_bucket_766, glam_args)
            _delta_749 = glam_release!(_delta_749, glam_args)
            _start_750 = glam_release!(_start_750, glam_args)
        else
            _condition_780 = glam_release!(_condition_780, glam_args)
            _G_L_759 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_762 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_773 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_762, _G_L_759, _bucket_773, _condition_779, _delta_749, _start_750, D, ) = kernel_f9a5034036a04327beabb265abf86e46(_delta_749, G, _start_750, D, _G_L_759, _G_H_762, _bucket_773, _remaining_774, _condition_779, finch_size(G, 0), finch_size(G, 1))
            _remaining_774 = glam_release!(_remaining_774, glam_args)
            while _condition_779[]
                _condition_779 = glam_release!(_condition_779, glam_args)
                _lo_776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_777 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_775 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_751, _G_H_762, _G_L_759, _bucket_773, _condition_778, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_1d714e893a0248679c394c7c3946ef66(_start_750, _bucket_773, _delta_749, D, _G_H_762, _G_L_759, _lo_776, _hi_777, _D_frontier_751, _count_775, _condition_778, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                _count_775 = glam_release!(_count_775, glam_args)
                while _condition_778[]
                    _condition_778 = glam_release!(_condition_778, glam_args)
                    __D_frontier_751_prev_785 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), ))
                    _D_reached_752 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), ))
                    _count_775 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_759_nonfill_809 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_759, 0), finch_size(_D_frontier_751, 1), ))
                    __D_frontier_751_prev_785, _D_frontier_751 = _D_frontier_751, __D_frontier_751_prev_785
                    (__D_frontier_751_prev_785, __G_L_759_nonfill_809, _D_frontier_751, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_778, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_e073cf3272314459a1e8d9c3562f0f7c(_D_frontier_751, _G_L_759, _lo_776, _hi_777, D, _G_H_762, _bucket_773, _delta_749, _start_750, __D_frontier_751_prev_785, _D_reached_752, _count_775, _condition_778, __G_L_759_nonfill_809, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(_G_L_759, 0), finch_size(_G_L_759, 1), finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), finch_size(_D_reached_752, 0), finch_size(_D_reached_752, 1))
                    _count_775 = glam_release!(_count_775, glam_args)
                    while _condition_778[]
                        _condition_778 = glam_release!(_condition_778, glam_args)
                        _active_786 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                        _active_result_810 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                        __D_reached_752_new_807 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                        __D_reached_752_merged_808 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                        _count_775 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_752, glam_args)
                        (__D_frontier_751_prev_785, __G_L_759_nonfill_809, _D_frontier_751, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_778, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_d308a9f3c9c4410fb6f4f7cae066c0fc(__D_frontier_751_prev_785, _D_frontier_751, __G_L_759_nonfill_809, _G_L_759, _D_reached_752, _lo_776, _hi_777, D, _G_H_762, _bucket_773, _delta_749, _start_750, _active_786, _active_result_810, __D_reached_752_new_807, __D_reached_752_merged_808, _count_775, _condition_778, finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(__G_L_759_nonfill_809, 1), finch_size(_active_786, 0), finch_size(_active_786, 1), finch_size(_active_result_810, 0), finch_size(_active_result_810, 1), finch_size(__D_reached_752_merged_808, 0), finch_size(__D_reached_752_merged_808, 1))
                        __D_reached_752_new_807 = glam_release!(__D_reached_752_new_807, glam_args)
                        _active_786 = glam_release!(_active_786, glam_args)
                        _active_result_810 = glam_release!(_active_result_810, glam_args)
                        _count_775 = glam_release!(_count_775, glam_args)
                    end
                    _condition_778 = glam_release!(_condition_778, glam_args)
                    break
                end
                _condition_778 = glam_release!(_condition_778, glam_args)
                _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_752 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_751_prev_787, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_779, _delta_749, _start_750, D, ) = kernel_da81b67125eb46c6ba5e509040eb966a(D, _lo_776, _hi_777, _G_H_762, _bucket_773, _start_750, _delta_749, _G_L_759, _D_frontier_751, _D_reached_752, _remaining_774, _condition_779, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_762, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(_D_reached_752, 0), finch_size(_D_reached_752, 1))
                _hi_777 = glam_release!(_hi_777, glam_args)
                _lo_776 = glam_release!(_lo_776, glam_args)
                _remaining_774 = glam_release!(_remaining_774, glam_args)
                ___G_L_759_T_824_found_841 = glam_has_transpose(_G_L_759, (1, 0,))
                if ___G_L_759_T_824_found_841[]
                    ___G_L_759_T_824_found_841 = glam_release!(___G_L_759_T_824_found_841, glam_args)
                    __G_L_759_T_824 = glam_transpose(_G_L_759, (1, 0,))
                else
                    ___G_L_759_T_824_found_841 = glam_release!(___G_L_759_T_824_found_841, glam_args)
                    _init_arg_842 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _init_arg_843 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_frontier_751_prev_787, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_779, _delta_749, _init_arg_842, _init_arg_843, _start_750, D, ) = kernel_fade739810414fed88d5f1722da751f3(_G_L_759, __D_frontier_751_prev_787, _D_reached_752, _G_H_762, _bucket_773, _condition_779, _delta_749, _start_750, D, _init_arg_842, _init_arg_843)
                    _init_arg_842 = glam_release!(_init_arg_842, glam_args)
                    _init_arg_843 = glam_release!(_init_arg_843, glam_args)
                    __G_L_759_T_824 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_759, 1), finch_size(_G_L_759, 0), ))
                    ___G_L_759_T_824_staged_1665 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_759, 1), finch_size(_G_L_759, 0), ))
                    (__D_frontier_751_prev_787, __G_L_759_T_824, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_779, _delta_749, _start_750, D, ) = kernel_5b0f6528ba124e1ea34a8a6e06799916(_G_L_759, __D_frontier_751_prev_787, _D_reached_752, _G_H_762, _bucket_773, _condition_779, _delta_749, _start_750, D, __G_L_759_T_824, ___G_L_759_T_824_staged_1665, finch_size(_G_L_759, 0), finch_size(_G_L_759, 1), finch_size(___G_L_759_T_824_staged_1665, 0), finch_size(___G_L_759_T_824_staged_1665, 1))
                    ___G_L_759_T_824_staged_1665 = glam_release!(___G_L_759_T_824_staged_1665, glam_args)
                end
                __G_L_759_stored_827 = glam_dimension_size(_G_L_759, 1)
                ___G_L_759_T_824_stored_826 = glam_dimension_size(__G_L_759_T_824, 1)
                __G_H_762_nonfill_805 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_H_762, 0), finch_size(_G_H_762, 1), ))
                __G_L_759_nonfill_799 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_759, 0), finch_size(_G_L_759, 1), ))
                (___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_779, _delta_749, _start_750, D, ) = kernel_35d9c064c6c24e8d8d46e212c361cecb(_G_H_762, _G_L_759, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_L_759_T_824, __G_L_759_stored_827, _D_reached_752, _bucket_773, _condition_779, _delta_749, _start_750, D, __G_H_762_nonfill_805, __G_L_759_nonfill_799, finch_size(_G_H_762, 0), finch_size(_G_H_762, 1), finch_size(_G_L_759, 0), finch_size(_G_L_759, 1))
                while _condition_779[]
                    _condition_779 = glam_release!(_condition_779, glam_args)
                    _lo_776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_777 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_775 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_frontier_751, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_778, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_89ced0e36c9747acbc5831ab4c73c22f(_start_750, _bucket_773, _delta_749, D, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_reached_752, _G_H_762, _G_L_759, _lo_776, _hi_777, _D_frontier_751, _count_775, _condition_778, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                    _count_775 = glam_release!(_count_775, glam_args)
                    while _condition_778[]
                        _condition_778 = glam_release!(_condition_778, glam_args)
                        __D_frontier_751_prev_785 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), ))
                        (___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_frontier_751, _G_H_762, _G_L_759, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_9f1afdcb07f44f4c9a937ed7e5ddee14(_D_frontier_751, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _G_H_762, _G_L_759, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, __D_frontier_751_prev_785, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                        _D_reached_752 = glam_release!(_D_reached_752, glam_args)
                        __D_frontier_751_stored_825 = glam_dimension_size(_D_frontier_751, 1)
                        _push_pull_cost_828 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_829 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_frontier_751, _G_H_762, _G_L_759, _bucket_773, _delta_749, _hi_777, _lo_776, _push_pull_condition_830, _start_750, D, ) = kernel_2711b1e3890a45a5b57f42c75dfac23e(_D_frontier_751, __G_L_759_T_824, __D_frontier_751_stored_825, ___G_L_759_T_824_stored_826, _G_L_759, __G_L_759_stored_827, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_nonfill_799, _G_H_762, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, _push_pull_cost_828, _push_pull_cost_829, _push_pull_condition_830)
                        __D_frontier_751_stored_825 = glam_release!(__D_frontier_751_stored_825, glam_args)
                        _push_pull_cost_828 = glam_release!(_push_pull_cost_828, glam_args)
                        _push_pull_cost_829 = glam_release!(_push_pull_cost_829, glam_args)
                        if _push_pull_condition_830[]
                            _push_pull_condition_830 = glam_release!(_push_pull_condition_830, glam_args)
                            _D_reached_752 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(__G_L_759_T_824, 0), ))
                            _short_circuit_2010 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_9f22adc5845f4e0d9bc8e122a7717ef8(_D_frontier_751, __G_L_759_T_824, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_nonfill_799, __G_L_759_stored_827, _G_H_762, _G_L_759, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, _D_reached_752, _short_circuit_2010, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(__G_L_759_T_824, 0))
                            _D_frontier_751 = glam_release!(_D_frontier_751, glam_args)
                            _short_circuit_2010 = glam_release!(_short_circuit_2010, glam_args)
                        else
                            _push_pull_condition_830 = glam_release!(_push_pull_condition_830, glam_args)
                            _D_reached_752 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_751, 0), finch_size(_G_L_759, 1), ))
                            (___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_23def42a25df4a0daba29e81ed199a03(_D_frontier_751, _G_L_759, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _G_H_762, _bucket_773, _delta_749, _hi_777, _lo_776, _start_750, D, _D_reached_752, finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(_G_L_759, 1))
                            _D_frontier_751 = glam_release!(_D_frontier_751, glam_args)
                        end
                        _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_752, 0), finch_size(_D_reached_752, 1), ))
                        _count_775 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_frontier_751, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_778, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_24ff54ac134744f88f74bf9568147717(_D_reached_752, _lo_776, _hi_777, D, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _G_H_762, _G_L_759, _bucket_773, _delta_749, _start_750, _D_frontier_751, _count_775, _condition_778, finch_size(_D_reached_752, 0), finch_size(_D_reached_752, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1))
                        _count_775 = glam_release!(_count_775, glam_args)
                        while _condition_778[]
                            _condition_778 = glam_release!(_condition_778, glam_args)
                            _active_786 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                            _active_result_800 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                            __D_reached_752_new_797 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                            __D_reached_752_merged_798 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), ))
                            _count_775 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _condition_778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_752, glam_args)
                            (___G_L_759_T_824_stored_826, __D_frontier_751_prev_785, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_frontier_751, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_778, _delta_749, _hi_777, _lo_776, _start_750, D, ) = kernel_1ec532b327e34049b75cd975189a4a49(__D_frontier_751_prev_785, _D_frontier_751, __G_L_759_nonfill_799, _G_L_759, _D_reached_752, _lo_776, _hi_777, D, ___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_stored_827, _G_H_762, _bucket_773, _delta_749, _start_750, _active_786, _active_result_800, __D_reached_752_new_797, __D_reached_752_merged_798, _count_775, _condition_778, finch_size(__D_frontier_751_prev_785, 0), finch_size(__D_frontier_751_prev_785, 1), finch_size(_D_frontier_751, 0), finch_size(_D_frontier_751, 1), finch_size(__G_L_759_nonfill_799, 1), finch_size(_active_786, 0), finch_size(_active_786, 1), finch_size(_active_result_800, 0), finch_size(_active_result_800, 1), finch_size(__D_reached_752_merged_798, 0), finch_size(__D_reached_752_merged_798, 1))
                            __D_reached_752_new_797 = glam_release!(__D_reached_752_new_797, glam_args)
                            _active_786 = glam_release!(_active_786, glam_args)
                            _active_result_800 = glam_release!(_active_result_800, glam_args)
                            _count_775 = glam_release!(_count_775, glam_args)
                        end
                        _condition_778 = glam_release!(_condition_778, glam_args)
                        break
                    end
                    _condition_778 = glam_release!(_condition_778, glam_args)
                    _D_frontier_751 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_788 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_result_806 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_752_new_803 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_752_merged_804 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_752, glam_args)
                    (___G_L_759_T_824_stored_826, __D_frontier_751_prev_787, __G_H_762_nonfill_805, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _D_reached_752, _G_H_762, _G_L_759, _bucket_773, _condition_779, _delta_749, _start_750, D, ) = kernel_aa3f1ffb24fb4e4da214a332b7492778(D, _lo_776, _hi_777, __D_frontier_751_prev_787, __G_H_762_nonfill_805, _G_H_762, _D_reached_752, _bucket_773, _start_750, _delta_749, ___G_L_759_T_824_stored_826, __G_L_759_T_824, __G_L_759_nonfill_799, __G_L_759_stored_827, _G_L_759, _D_frontier_751, _active_788, _active_result_806, __D_reached_752_new_803, __D_reached_752_merged_804, _remaining_774, _condition_779, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_751_prev_787, 0), finch_size(__D_frontier_751_prev_787, 1), finch_size(__G_H_762_nonfill_805, 1), finch_size(_D_frontier_751, 1), finch_size(_active_788, 0), finch_size(_active_788, 1), finch_size(_active_result_806, 0), finch_size(_active_result_806, 1), finch_size(__D_reached_752_merged_804, 0), finch_size(__D_reached_752_merged_804, 1))
                    __D_reached_752_new_803 = glam_release!(__D_reached_752_new_803, glam_args)
                    _D_frontier_751 = glam_release!(_D_frontier_751, glam_args)
                    _active_788 = glam_release!(_active_788, glam_args)
                    _active_result_806 = glam_release!(_active_result_806, glam_args)
                    _hi_777 = glam_release!(_hi_777, glam_args)
                    _lo_776 = glam_release!(_lo_776, glam_args)
                    _remaining_774 = glam_release!(_remaining_774, glam_args)
                end
                _condition_779 = glam_release!(_condition_779, glam_args)
                break
            end
            _condition_779 = glam_release!(_condition_779, glam_args)
            _G_H_762 = glam_release!(_G_H_762, glam_args)
            _G_L_759 = glam_release!(_G_L_759, glam_args)
            _bucket_773 = glam_release!(_bucket_773, glam_args)
            _delta_749 = glam_release!(_delta_749, glam_args)
            _start_750 = glam_release!(_start_750, glam_args)
        end
    else
        _condition_782 = glam_release!(_condition_782, glam_args)
        _init_arg_853 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_854 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_853, _init_arg_854, D, G, ) = kernel_1b404800707e48aebdb45de5bb231b29(D, G, _init_arg_853, _init_arg_854)
        _init_arg_853 = glam_release!(_init_arg_853, glam_args)
        _init_arg_854 = glam_release!(_init_arg_854, glam_args)
        _changed_851 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_851, D, G, ) = kernel_e861be99f8b3437dbd54c58aebb943ef(D, G, _changed_851)
        while _changed_851[]
            _changed_851 = glam_release!(_changed_851, glam_args)
            _D_prev_789 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_789, D, G, ) = kernel_b39bcd8430314dd3bb154a6228435170(D, G, _D_prev_789, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            __G_T_831_found_844 = glam_has_transpose(G, (1, 0,))
            if __G_T_831_found_844[]
                __G_T_831_found_844 = glam_release!(__G_T_831_found_844, glam_args)
                _G_T_831 = glam_transpose(G, (1, 0,))
            else
                __G_T_831_found_844 = glam_release!(__G_T_831_found_844, glam_args)
                _init_arg_845 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_846 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (_D_prev_789, _init_arg_845, _init_arg_846, D, G, ) = kernel_cbeaff7ca947463ba8f56bc395b03182(G, _D_prev_789, D, _init_arg_845, _init_arg_846)
                _init_arg_845 = glam_release!(_init_arg_845, glam_args)
                _init_arg_846 = glam_release!(_init_arg_846, glam_args)
                _G_T_831 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_831_staged_2332 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_789, _G_T_831, D, G, ) = kernel_f5e52e631c044851b53f9916fb84b965(G, _D_prev_789, D, _G_T_831, __G_T_831_staged_2332, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_831_staged_2332, 0), finch_size(__G_T_831_staged_2332, 1))
                __G_T_831_staged_2332 = glam_release!(__G_T_831_staged_2332, glam_args)
            end
            _G_stored_834 = glam_dimension_size(G, 1)
            __G_T_831_stored_833 = glam_dimension_size(_G_T_831, 1)
            _init_arg_849 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_850 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (__G_T_831_stored_833, _D_prev_789, _G_T_831, _G_stored_834, _init_arg_849, _init_arg_850, D, G, ) = kernel_ed7673b82e7544d39dd5afdb322dbf1e(D, __G_T_831_stored_833, _D_prev_789, _G_T_831, _G_stored_834, G, _init_arg_849, _init_arg_850)
            _init_arg_849 = glam_release!(_init_arg_849, glam_args)
            _init_arg_850 = glam_release!(_init_arg_850, glam_args)
            _changed_847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_831_stored_833, _D_prev_789, _G_T_831, _G_stored_834, _changed_847, D, G, ) = kernel_aba9f2f22732409bba8782eeaa2fdea0(__G_T_831_stored_833, _D_prev_789, _G_T_831, _G_stored_834, D, G, _changed_847)
            while _changed_847[]
                _changed_847 = glam_release!(_changed_847, glam_args)
                _D_prev_848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_790 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                (__G_T_831_stored_833, _D_prev_789, _D_prev_848, _G_T_831, _G_stored_834, _active_790, D, G, ) = kernel_f21668b314164be9bda04f8a6e6f6125(D, _D_prev_789, __G_T_831_stored_833, _G_T_831, _G_stored_834, G, _D_prev_848, _active_790, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_789, 0), finch_size(_D_prev_789, 1), finch_size(_active_790, 0), finch_size(_active_790, 1))
                __active_790_stored_832 = glam_dimension_size(_active_790, 1)
                _push_pull_cost_835 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_836 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_831_stored_833, _D_prev_789, _D_prev_848, _G_T_831, _G_stored_834, _active_790, _push_pull_condition_837, D, G, ) = kernel_70027773e10c4bce91d0abd1b22b173f(_active_790, _G_T_831, __active_790_stored_832, __G_T_831_stored_833, G, _G_stored_834, _D_prev_789, _D_prev_848, D, _push_pull_cost_835, _push_pull_cost_836, _push_pull_condition_837)
                __active_790_stored_832 = glam_release!(__active_790_stored_832, glam_args)
                _push_pull_cost_835 = glam_release!(_push_pull_cost_835, glam_args)
                _push_pull_cost_836 = glam_release!(_push_pull_cost_836, glam_args)
                if _push_pull_condition_837[]
                    _push_pull_condition_837 = glam_release!(_push_pull_condition_837, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_790, 0), finch_size(_G_T_831, 0), ))
                    _short_circuit_2473 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__G_T_831_stored_833, _D_prev_789, _D_prev_848, _G_T_831, _G_stored_834, D, D_new, G, ) = kernel_54da495e641a441981ea0a49b17093ae(_active_790, _G_T_831, __G_T_831_stored_833, _D_prev_789, _D_prev_848, _G_stored_834, D, G, D_new, _short_circuit_2473, finch_size(_active_790, 0), finch_size(_active_790, 1), finch_size(_G_T_831, 0))
                    _active_790 = glam_release!(_active_790, glam_args)
                    _short_circuit_2473 = glam_release!(_short_circuit_2473, glam_args)
                else
                    _push_pull_condition_837 = glam_release!(_push_pull_condition_837, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_790, 0), finch_size(G, 1), ))
                    (__G_T_831_stored_833, _D_prev_789, _D_prev_848, _G_T_831, _G_stored_834, D, D_new, G, ) = kernel_08f8e97b0b574b4a9b64177fc3b0b04a(_active_790, G, __G_T_831_stored_833, _D_prev_789, _D_prev_848, _G_T_831, _G_stored_834, D, D_new, finch_size(_active_790, 0), finch_size(_active_790, 1), finch_size(G, 1))
                    _active_790 = glam_release!(_active_790, glam_args)
                end
                _changed_847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_831_stored_833, _D_prev_789, _G_T_831, _G_stored_834, _changed_847, D, G, ) = kernel_0ed7af60fb7d4b679191b006d8de75f2(D, D_new, _D_prev_848, __G_T_831_stored_833, _D_prev_789, _G_T_831, _G_stored_834, G, _changed_847, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                _D_prev_848 = glam_release!(_D_prev_848, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_847 = glam_release!(_changed_847, glam_args)
            break
        end
        _changed_851 = glam_release!(_changed_851, glam_args)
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
