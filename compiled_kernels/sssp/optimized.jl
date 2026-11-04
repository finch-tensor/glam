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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#0, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e84644dc9a7549d7a1a6d4b16cc2ff25(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#32 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#33 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#33, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_824d345e28494bf3bfc84e6b286a34e3(v0,v1,v2,v3,v4,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= true
        for v8 = 1:v6
            for v9 = 1:v7
                v3[] &= (0 <= v2[v9,v8])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v0,v2
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#6 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#7 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#31 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#31, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_19d06a12c95a40c8a672c937d98de8bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v2 .= 0.0
        for v11 = 1:v8
            for v12 = 1:v9
                v2[] += ifelse(!isequal(v0[v12,v11],Inf),abs(v0[v12,v11]),0.0)
            end
        end
        v3 .= 0
        for v13 = 1:v8
            for v14 = 1:v9
                v3[] += !isequal(v0[v14,v13],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v15 = 1:v10
            v5[] <<min>>= v1[v15]
        end
        v6 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v6[] &= Finch.or(isequal(v0[v17,v16],Inf),!((v4[] <= v0[v17,v16])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 3
# arguments: #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_93a1162735fc490199ddc0669b6f5ac6(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#63_staged#268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#63, #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_29c5af2ffb3f46c6843a894e2829f38c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v14)
        v7 .= Inf
        for v15 = 1:v8
            for v16 = 1:v9
                if !isequal(v0[v16,v15],Inf)
                    v7[v15,v16] <<Finch.initwrite(Inf)>>= v0[v16,v15]
                end
            end
        end
        v6 .= Inf
        for v17 = 1:v13
            for v18 = 1:v14
                if !isequal(v7[v18,v17],Inf)
                    v6[v18,v17] <<Finch.initwrite(Inf)>>= v7[v18,v17]
                end
            end
        end
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

# block kernel 5
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#63_stored#65, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_aaf86c0e775f4eaabb78a4dcc65d005a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v17 = 1:v10
            for v18 = 1:v11
                if !isequal(!isequal(v0[v18,v17],Inf),false)
                    v9[v18,v17] <<Finch.initwrite(false)>>= !isequal(v0[v18,v17],Inf)
                end
            end
        end
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 6
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_2ef27dd1b29042219bbd341fdb656994(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v23 = 1:v15
            if !isequal(ifelse(Finch.and((v3[v23] >= v10[]),(v3[v23] < v11[])),v3[v23],Inf),Inf)
                v12[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v23] >= v10[]),(v3[v23] < v11[])),v3[v23],Inf)
            end
        end
        v13 .= 0
        for v24 = 1:v22
            v13[] += !isequal(v12[v24],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v12,v6,v7,v8,v1,v14,v2,v11,v10,v0,v3,v9
    end
end)

# block kernel 7
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_37eef9a64e7a4769b6278473747e2ded(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v13[v23] <<Finch.initwrite(Inf)>>= v0[v23]
            end
        end
        return v13,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 8
# arguments: #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#64 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#67 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#69 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #delta#2, #hi#21, #lo#20, #push_pull_condition#69, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9d50d448f7a3486db425303409d1929e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v5,v2,v6,v7,v0,v8,v4,v9,v10,v11,v12,v17,v13,v14,v3
    end
end)

# block kernel 9
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#480 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_7be5c094112f484fa10d4dc6f1499295(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v26 = 1:v17
            v15 .= Inf
            for v27 = 1:v16
                v15[] <<min>>= (v0[Finch.follow(v27)] + v1[v27,v26])
            end
            if !isequal(v15[],Inf)
                v14[v26] <<min>>= v15[]
            end
        end
        return v2,v3,v4,v14,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 10
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_2b1e10ba680344dcb08404c38bb0e5c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v25 = 1:v15
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v1[v26,v25]),Inf)
                        v14[v26] <<min>>= (v0[v25] + v1[v26,v25])
                    end
                end
            end
        end
        return v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 11
# arguments: #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_f1d0f3e746704d70ab0ca76d98f2de70(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v26)
        v14 .= Inf
        for v27 = 1:v17
            if !isequal(ifelse(Finch.and(Finch.and((v0[v27] >= v1[]),(v0[v27] < v2[])),!isequal(min(v0[v27],v3[v27]),v3[v27])),v0[v27],Inf),Inf)
                v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v27] >= v1[]),(v0[v27] < v2[])),!isequal(min(v0[v27],v3[v27]),v3[v27])),v0[v27],Inf)
            end
        end
        for v28 = 1:v17
            v3[v28] <<min>>= v0[v28]
        end
        v15 .= 0
        for v29 = 1:v26
            v15[] += !isequal(v14[v29],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v14,v0,v7,v8,v9,v10,v16,v11,v2,v1,v12,v3,v13
    end
end)

# block kernel 12
# arguments: ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#45 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #active_result#45, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_9e755bae0c00427184a3e5822903c21e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v27)
        v15 .= false
        for v29 = 1:v17
            if !isequal(!isequal(v0[v29],v1[v29]),false)
                v15[v29] <<Finch.initwrite(false)>>= !isequal(v0[v29],v1[v29])
            end
        end
        for v30 = 1:v27
            if v15[v30]
                v0[v30] := v1[v30]
            end
        end
        v16 .= false
        for v31 = 1:v27
            if !isequal(v15[v31],false)
                for v32 = 1:v20
                    if !isequal(Finch.and(v15[v31],v2[v32,v31]),false)
                        v16[v32] |= Finch.and(v15[v31],v2[v32,v31])
                    end
                end
            end
        end
        return v0,v3,v4,v1,v5,v6,v2,v7,v16,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: ##active_result#45_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#45 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#75 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#77 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #active_result#45, #bucket#17, #delta#2, #hi#21, #lo#20, #push_pull_condition#77, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa64edb90b134e858b3347468603b5b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v3,v8,v9,v1,v10,v5,v11,v12,v13,v14,v15,v20,v16,v17,v4
    end
end)

# block kernel 14
# arguments: #active_result#45 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#5_new#42 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#717 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#34, ##D_reached#5_new#42, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #active_result#45, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f2e01034dbb34dcb96e37f2a5c057c78(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v30 = 1:v18
            if !isequal(v0[v30],false)
                v17 .= Inf
                for v31 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v30],0,Inf) + v1[Finch.follow(v31)] + v2[v31,v30])
                end
                if !isequal(v17[],Inf)
                    v16[v30] <<min>>= v17[]
                end
            end
        end
        return v3,v16,v4,v5,v6,v2,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 15
# arguments: #active_result#45 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#42 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, ##D_reached#5_new#42, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #active_result#45, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_caee75bc665a476e90f53a7f7c9197ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v29 = 1:v18
            if !isequal(v1[v29],Inf)
                for v30 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v30)],0,Inf) + v1[v29] + v2[v30,v29]),Inf)
                        v16[v30] <<min>>= (ifelse(v0[Finch.follow(v30)],0,Inf) + v1[v29] + v2[v30,v29])
                    end
                end
            end
        end
        return v3,v16,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v2
    end
end)

# block kernel 16
# arguments: #active_result#45 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#5_new#42 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#5_merged#43 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, ##G_T#63_stored#65, ##G_T#70_stored#73, #D_frontier#4, #D_reached#5, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_bc856dd077ae40e3b257d441c93e0d04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31,v32)
        v16 .= Inf
        for v33 = 1:v20
            if !isequal(ifelse(v0[v33],v1[v33],v2[v33]),Inf)
                v16[v33] <<Finch.initwrite(Inf)>>= ifelse(v0[v33],v1[v33],v2[v33])
            end
        end
        v17 .= Inf
        for v34 = 1:v31
            if !isequal(ifelse(Finch.and(Finch.and((v16[v34] >= v3[]),(v16[v34] < v4[])),!isequal(min(v16[v34],v5[v34]),v5[v34])),v16[v34],Inf),Inf)
                v17[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v34] >= v3[]),(v16[v34] < v4[])),!isequal(min(v16[v34],v5[v34]),v5[v34])),v16[v34],Inf)
            end
        end
        for v35 = 1:v31
            v5[v35] <<min>>= v16[v35]
        end
        v18 .= 0
        for v36 = 1:v32
            v18[] += !isequal(v17[v36],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v17,v16,v9,v10,v11,v12,v19,v13,v4,v3,v14,v5,v15
    end
end)

# block kernel 17
# arguments: #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#63_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#70_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#63 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#63_stored#65, ##G_T#70_stored#73, #G_T#63, #G_nonfill#44, #G_stored#66, #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
    Finch.@finch_kernel function kernel_9be4af82b740461c914ee95e2d307fcc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v10 .= 0
        for v19 = 1:v12
            v10[] += Finch.and((v1[v19] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v19],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

# block kernel 18
# arguments: #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_ed4cc566fe3c4870ae0335f5c8b041c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v16 = 1:v9
            for v17 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf),Inf)
                    v4[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf)
                end
            end
        end
        v5 .= Inf
        for v18 = 1:v9
            for v19 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf)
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

# block kernel 19
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_fda44884a73843e0a8b15627d015762f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            if !isequal(ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf),Inf)
                v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
            end
        end
        v9 .= 0
        for v18 = 1:v16
            v9[] += !isequal(v8[v18],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v5,v1,v10,v2,v7,v6,v0,v3
    end
end)

# block kernel 20
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_02c18c56fa0c475d9e095535cbc37c00(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v15
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        v0 .= Inf
        for v23 = 1:v20
            if !isequal(ifelse(Finch.and(Finch.and((v10[v23] >= v2[]),(v10[v23] < v3[])),!isequal(min(v10[v23],v4[v23]),v4[v23])),v10[v23],Inf),Inf)
                v0[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v23] >= v2[]),(v10[v23] < v3[])),!isequal(min(v10[v23],v4[v23]),v4[v23])),v10[v23],Inf)
            end
        end
        for v24 = 1:v20
            v4[v24] <<min>>= v10[v24]
        end
        v11 .= 0
        for v25 = 1:v13
            v11[] += !isequal(v0[v25],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 21
# arguments: #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#10_T#78_staged#978 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#78, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_026bc7ef5cd943bcb0b129895253dddb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v13 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                if !isequal(v0[v27,v26],Inf)
                    v13[v26,v27] <<Finch.initwrite(Inf)>>= v0[v27,v26]
                end
            end
        end
        v12 .= Inf
        for v28 = 1:v24
            for v29 = 1:v25
                if !isequal(v13[v29,v28],Inf)
                    v12[v29,v28] <<Finch.initwrite(Inf)>>= v13[v29,v28]
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 22
# arguments: #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_nonfill#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#78, ##G_L#10_nonfill#58, ##G_L#10_stored#82, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d02c82c1ac4e4b4cbba5ef70a12fdd80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                if !isequal(!isequal(v0[v28,v27],Inf),false)
                    v14[v28,v27] <<Finch.initwrite(false)>>= !isequal(v0[v28,v27],Inf)
                end
            end
        end
        return v1,v2,v14,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 23
# arguments: ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_nonfill#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_L#10_T#78_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#59 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_L#10_T#78_stored#81, ##D_frontier#4_prev#36, ##G_L#10_T#78, ##G_L#10_nonfill#58, ##G_L#10_stored#82, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#59, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_c128b27c536940c3b759d5d8772ffe0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v29)
        v15 .= false
        for v31 = 1:v17
            if !isequal(!isequal(v0[v31],v1[v31]),false)
                v15[v31] <<Finch.initwrite(false)>>= !isequal(v0[v31],v1[v31])
            end
        end
        for v32 = 1:v29
            if v15[v32]
                v0[v32] := v1[v32]
            end
        end
        v16 .= false
        for v33 = 1:v29
            if !isequal(v15[v33],false)
                for v34 = 1:v20
                    if !isequal(Finch.and(v15[v33],v2[v34,v33]),false)
                        v16[v34] |= Finch.and(v15[v33],v2[v34,v33])
                    end
                end
            end
        end
        return v3,v0,v4,v2,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 24
# arguments: ##active_result#59_stored#79 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#80 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#78_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_nonfill#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#59 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#83 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#84 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#85 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#10_T#78_stored#81, ##D_frontier#4_prev#36, ##G_L#10_T#78, ##G_L#10_nonfill#58, ##G_L#10_stored#82, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#59, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#85, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fc516e2db5a24ce5a92242d44bc5c70f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v3,v6,v1,v7,v5,v8,v9,v10,v4,v11,v12,v13,v14,v15,v20,v16,v17
    end
end)

# block kernel 25
# arguments: #active_result#59 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#10_T#78_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_nonfill#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#56 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1174 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_L#10_T#78_stored#81, ##D_frontier#4_prev#36, ##D_reached#5_new#56, ##G_L#10_T#78, ##G_L#10_nonfill#58, ##G_L#10_stored#82, #D_reached#5, #G_H#13, #G_L#10, #active_result#59, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_40ad3f5a04b949809f2d0cffda6baa12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],false)
                v17 .= Inf
                for v33 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v32],0,Inf) + v1[Finch.follow(v33)] + v2[v33,v32])
                end
                if !isequal(v17[],Inf)
                    v16[v32] <<min>>= v17[]
                end
            end
        end
        return v3,v4,v16,v2,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 26
# arguments: #active_result#59 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#10_T#78_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#56 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_L#10_T#78_stored#81, ##D_frontier#4_prev#36, ##D_reached#5_new#56, ##G_L#10_T#78, ##G_L#10_nonfill#58, ##G_L#10_stored#82, #D_reached#5, #G_H#13, #G_L#10, #active_result#59, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_5ff084a5ed9a496aa1faf6b56e3d08f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v31 = 1:v18
            if !isequal(v1[v31],Inf)
                for v32 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31]),Inf)
                        v16[v32] <<min>>= (ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31])
                    end
                end
            end
        end
        return v3,v4,v16,v5,v6,v7,v8,v9,v2,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 27
# arguments: #active_result#59 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#5_new#56 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_L#10_T#78_stored#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#5_merged#57 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#10_T#78_stored#81, ##D_frontier#4_prev#36, ##G_L#10_T#78, ##G_L#10_nonfill#58, ##G_L#10_stored#82, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_2ec5349b9f494cc482cd7ce90b5227a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v33,v34)
        v16 .= Inf
        for v35 = 1:v20
            if !isequal(ifelse(v0[v35],v1[v35],v2[v35]),Inf)
                v16[v35] <<Finch.initwrite(Inf)>>= ifelse(v0[v35],v1[v35],v2[v35])
            end
        end
        v17 .= Inf
        for v36 = 1:v33
            if !isequal(ifelse(Finch.and(Finch.and((v16[v36] >= v3[]),(v16[v36] < v4[])),!isequal(min(v16[v36],v5[v36]),v5[v36])),v16[v36],Inf),Inf)
                v17[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v36] >= v3[]),(v16[v36] < v4[])),!isequal(min(v16[v36],v5[v36]),v5[v36])),v16[v36],Inf)
            end
        end
        for v37 = 1:v33
            v5[v37] <<min>>= v16[v37]
        end
        v18 .= 0
        for v38 = 1:v34
            v18[] += !isequal(v17[v38],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v17,v16,v11,v12,v13,v19,v14,v4,v3,v15,v5
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#38, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_4305c65dd9554005bf506fec4cdea10c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v12
            if !isequal(ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf),Inf)
                v8[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf)
            end
        end
        v9 .= Inf
        for v20 = 1:v17
            if !isequal(v8[v20],Inf)
                for v21 = 1:v14
                    if !isequal((v8[v20] + v3[v21,v20]),Inf)
                        v9[v21] <<min>>= (v8[v20] + v3[v21,v20])
                    end
                end
            end
        end
        for v22 = 1:v18
            v0[v22] <<min>>= v9[v22]
        end
        v4[] += 1
        v10 .= 0
        for v23 = 1:v12
            v10[] += Finch.and((v0[v23] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v23],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 29
# arguments: #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#10_T#86_staged#1336 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#4_prev#38, ##G_L#10_T#86, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_8c9e075607fe45619c047612b227323e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v21)
        v10 .= Inf
        for v22 = 1:v11
            for v23 = 1:v12
                if !isequal(v0[v23,v22],Inf)
                    v10[v22,v23] <<Finch.initwrite(Inf)>>= v0[v23,v22]
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v20
            for v25 = 1:v21
                if !isequal(v10[v25,v24],Inf)
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= v10[v25,v24]
                end
            end
        end
        return v1,v9,v2,v3,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 30
# arguments: #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_staged#1374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_L#10_T#86, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_99e342b06c164b48885fbe14ad65bfa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v24,v25)
        v12 .= Inf
        for v26 = 1:v13
            for v27 = 1:v14
                if !isequal(v0[v27,v26],Inf)
                    v12[v26,v27] <<Finch.initwrite(Inf)>>= v0[v27,v26]
                end
            end
        end
        v11 .= Inf
        for v28 = 1:v24
            for v29 = 1:v25
                if !isequal(v12[v29,v28],Inf)
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= v12[v29,v28]
                end
            end
        end
        return v1,v11,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 31
# arguments: #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_L#10_T#86_stored#88, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8a3b3a8fe3364ebbbd8eef2948f1ca0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v28 = 1:v15
            for v29 = 1:v16
                if !isequal(!isequal(v0[v29,v28],Inf),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],Inf)
                end
            end
        end
        return v1,v2,v3,v14,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ce3c32f147d64fd9a77f11e0e4c9c6ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v32 = 1:v17
            for v33 = 1:v18
                if !isequal(!isequal(v0[v33,v32],Inf),false)
                    v16[v33,v32] <<Finch.initwrite(false)>>= !isequal(v0[v33,v32],Inf)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v16,v8,v9,v10,v0,v11,v12,v13,v14,v15
    end
end)

# block kernel 33
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_800b0d258a1746e78b82f3dfcf968db1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v19 .= Inf
        for v38 = 1:v22
            if !isequal(ifelse(Finch.and((v3[v38] >= v17[]),(v3[v38] < v18[])),v3[v38],Inf),Inf)
                v19[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v38] >= v17[]),(v3[v38] < v18[])),v3[v38],Inf)
            end
        end
        v20 .= 0
        for v39 = 1:v37
            v20[] += !isequal(v19[v39],Inf)
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v19,v14,v15,v16,v1,v21,v2,v18,v17,v0,v3
    end
end)

# block kernel 34
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
    Finch.@finch_kernel function kernel_359bba6f80ea4bbab724d1e0961a10be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= Inf
        for v36 = 1:v20
            if !isequal(v0[v36],Inf)
                v19[v36] <<Finch.initwrite(Inf)>>= v0[v36]
            end
        end
        return v1,v2,v3,v19,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 35
# arguments: ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#91 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#92 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#92, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d475cd28a95646509dfc6c83af37eb08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v5,v2,v6,v7,v8,v9,v10,v11,v0,v12,v4,v13,v14,v3,v15,v16,v17,v18,v23,v19,v20
    end
end)

# block kernel 36
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1764 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{Inf, Float64}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_1d34793ffeee4badaa6423eb5aaa8b99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= Inf
        for v39 = 1:v23
            v21 .= Inf
            for v40 = 1:v22
                v21[] <<min>>= (v0[Finch.follow(v40)] + v1[v40,v39])
            end
            if !isequal(v21[],Inf)
                v20[v39] <<min>>= v21[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 37
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_ed5a874863d148bbac510b6a105d6ed0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= Inf
        for v38 = 1:v21
            if !isequal(v0[v38],Inf)
                for v39 = 1:v23
                    if !isequal((v0[v38] + v1[v39,v38]),Inf)
                        v20[v39] <<min>>= (v0[v38] + v1[v39,v38])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v13,v1,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 38
# arguments: #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_7c545db32eb24e8d85dd8cfdc537be1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v39)
        v20 .= Inf
        for v40 = 1:v23
            if !isequal(ifelse(Finch.and(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),!isequal(min(v0[v40],v3[v40]),v3[v40])),v0[v40],Inf),Inf)
                v20[v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),!isequal(min(v0[v40],v3[v40]),v3[v40])),v0[v40],Inf)
            end
        end
        for v41 = 1:v23
            v3[v41] <<min>>= v0[v41]
        end
        v21 .= 0
        for v42 = 1:v39
            v21[] += !isequal(v20[v42],Inf)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20,v0,v15,v16,v17,v22,v18,v2,v1,v19,v3
    end
end)

# block kernel 39
# arguments: ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#50, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
        v26 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_88025ce5879849f7a793d9ea89a2c512(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v26,v40)
        v21 .= false
        for v42 = 1:v23
            if !isequal(!isequal(v0[v42],v1[v42]),false)
                v21[v42] <<Finch.initwrite(false)>>= !isequal(v0[v42],v1[v42])
            end
        end
        for v43 = 1:v40
            if v21[v43]
                v0[v43] := v1[v43]
            end
        end
        v22 .= false
        for v44 = 1:v40
            if !isequal(v21[v44],false)
                for v45 = 1:v26
                    if !isequal(Finch.and(v21[v44],v2[v45,v44]),false)
                        v22[v45] |= Finch.and(v21[v44],v2[v45,v44])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v6,v7,v8,v9,v10,v2,v11,v1,v12,v13,v14,v22,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 40
# arguments: ##active_result#50_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#95 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#98 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#99 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#100 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#50, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#100, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e4c9c2f6ad8444b18720f742e23c29da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        v24[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v25 .= 0.0
        v25[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= (v24[] <= v25[])
        return v6,v7,v3,v8,v9,v10,v11,v12,v1,v13,v5,v14,v15,v16,v4,v17,v18,v19,v20,v21,v26,v22,v23
    end
end)

# block kernel 41
# arguments: #active_result#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#47 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2096 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##D_reached#5_new#47, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #active_result#50, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.ShortCircuitScalar{Inf, Float64}()
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_61e19d4151fa44fbb4f685a4a27226a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= Inf
        for v43 = 1:v24
            if !isequal(v0[v43],false)
                v23 .= Inf
                for v44 = 1:v25
                    v23[] <<min>>= (ifelse(v0[v43],0,Inf) + v1[Finch.follow(v44)] + v2[v44,v43])
                end
                if !isequal(v23[],Inf)
                    v22[v43] <<min>>= v23[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v22,v8,v9,v10,v2,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 42
# arguments: #active_result#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#47 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##D_reached#5_new#47, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #active_result#50, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cf42fccbf2144ce4a813f98bbaba5e5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= Inf
        for v42 = 1:v24
            if !isequal(v1[v42],Inf)
                for v43 = 1:v23
                    if !isequal((ifelse(v0[Finch.follow(v43)],0,Inf) + v1[v42] + v2[v43,v42]),Inf)
                        v22[v43] <<min>>= (ifelse(v0[Finch.follow(v43)],0,Inf) + v1[v42] + v2[v43,v42])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v22,v8,v9,v10,v11,v12,v13,v14,v15,v2,v0,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 43
# arguments: #active_result#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#5_new#47 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#5_merged#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = 1
        v44 = 1
        v45 = 1
    Finch.@finch_kernel function kernel_2c8762c333e7496ab4e5bb63863ca0a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v44,v45)
        v22 .= Inf
        for v46 = 1:v26
            if !isequal(ifelse(v0[v46],v1[v46],v2[v46]),Inf)
                v22[v46] <<Finch.initwrite(Inf)>>= ifelse(v0[v46],v1[v46],v2[v46])
            end
        end
        v23 .= Inf
        for v47 = 1:v44
            if !isequal(ifelse(Finch.and(Finch.and((v22[v47] >= v3[]),(v22[v47] < v4[])),!isequal(min(v22[v47],v5[v47]),v5[v47])),v22[v47],Inf),Inf)
                v23[v47] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v22[v47] >= v3[]),(v22[v47] < v4[])),!isequal(min(v22[v47],v5[v47]),v5[v47])),v22[v47],Inf)
            end
        end
        for v48 = 1:v44
            v5[v48] <<min>>= v22[v48]
        end
        v24 .= 0
        for v49 = 1:v45
            v24[] += !isequal(v23[v49],Inf)
        end
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= (v24[] > 0)
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v19,v25,v20,v4,v3,v21,v5
    end
end)

# block kernel 44
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#39 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v23 = 1
        v25 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_235a7ba197df4e109b0ca99741f75949(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v38)
        v19 .= Inf
        for v40 = 1:v22
            if !isequal(ifelse(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),v0[v40],Inf),Inf)
                v19[v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),v0[v40],Inf)
            end
        end
        v20 .= false
        for v41 = 1:v23
            if !isequal(!isequal(v3[v41],v19[v41]),false)
                v20[v41] <<Finch.initwrite(false)>>= !isequal(v3[v41],v19[v41])
            end
        end
        for v42 = 1:v38
            if v20[v42]
                v3[v42] := v19[v42]
            end
        end
        v21 .= false
        for v43 = 1:v38
            if !isequal(v20[v43],false)
                for v44 = 1:v25
                    if !isequal(Finch.and(v20[v43],v4[v44,v43]),false)
                        v21[v44] |= Finch.and(v20[v43],v4[v44,v43])
                    end
                end
            end
        end
        return v5,v6,v7,v3,v8,v4,v9,v10,v11,v12,v19,v13,v14,v15,v21,v16,v17,v18,v0
    end
end)

# block kernel 45
# arguments: ##active_result#55_stored#102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #push_pull_condition#108, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6bbfad25606c409289716d6422e8653f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v3,v6,v7,v8,v1,v9,v5,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v23,v19,v20
    end
end)

# block kernel 46
# arguments: #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2374 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#38, ##D_reached#5_new#52, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_105d64ee7d9b499186aac54ae765b686(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= Inf
        for v39 = 1:v21
            if !isequal(v0[v39],false)
                v20 .= Inf
                for v40 = 1:v22
                    v20[] <<min>>= (ifelse(v0[v39],0,Inf) + v1[Finch.follow(v40)] + v2[v40,v39])
                end
                if !isequal(v20[],Inf)
                    v19[v39] <<min>>= v20[]
                end
            end
        end
        return v3,v4,v5,v6,v19,v2,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 47
# arguments: #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#38, ##D_reached#5_new#52, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_775caa4173f543a2995a2c363c0c4c08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= Inf
        for v38 = 1:v21
            if !isequal(v1[v38],Inf)
                for v39 = 1:v20
                    if !isequal((ifelse(v0[Finch.follow(v39)],0,Inf) + v1[v38] + v2[v39,v38]),Inf)
                        v19[v39] <<min>>= (ifelse(v0[Finch.follow(v39)],0,Inf) + v1[v38] + v2[v39,v38])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v19,v7,v8,v9,v10,v11,v12,v13,v2,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 48
# arguments: #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#5_new#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#13_T#101_stored#104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#86_stored#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#10_T#93_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_nonfill#54 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#13_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_T#86 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_nonfill#49 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#10_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#5_merged#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#13_T#101_stored#104, ###G_L#10_T#86_stored#88, ###G_L#10_T#93_stored#96, ##D_frontier#4_prev#38, ##G_H#13_T#101, ##G_H#13_nonfill#54, ##G_H#13_stored#105, ##G_L#10_T#86, ##G_L#10_nonfill#49, ##G_L#10_stored#89, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v25 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_d484a83458f24b4b90bf36547ccfacb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v25,v39)
        v19 .= Inf
        for v40 = 1:v22
            if !isequal(ifelse(v0[v40],v1[v40],v2[v40]),Inf)
                v19[v40] <<Finch.initwrite(Inf)>>= ifelse(v0[v40],v1[v40],v2[v40])
            end
        end
        for v41 = 1:v39
            v3[v41] <<min>>= v19[v41]
        end
        v4[] += 1
        v20 .= 0
        for v42 = 1:v25
            v20[] += Finch.and((v3[v42] >= (v5[] + (v4[] * v6[]))),!isequal(v3[v42],Inf))
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19,v17,v18,v4,v21,v6,v5,v3
    end
end)

# block kernel 49
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#141, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_22201cb091824ced8f2ab086c55caf3c(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#40, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_d71c9ddc3a264e2d98ac241265ecdf99(v0,v1,v2,v3,v4,v6,v8)
        v2 .= Inf
        for v9 = 1:v4
            v2[v9] <<Finch.initwrite(Inf)>>= v0[v9]
        end
        v3 .= Inf
        for v10 = 1:v4
            if !isequal(v0[v10],Inf)
                for v11 = 1:v6
                    v3[v11] <<min>>= (v0[v10] + v1[v11,v10])
                end
            end
        end
        for v12 = 1:v8
            v0[v12] <<min>>= v3[v12]
        end
        return v2,v0,v3,v1
    end
end)

# block kernel 51
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#109_staged#2579 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#40, #G_T#109, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_58b8dc4d85754b4988130f902d10ef5a(v0,v1,v2,v3,v4,v5,v6,v7,v13,v14)
        v5 .= Inf
        for v15 = 1:v6
            for v16 = 1:v7
                if !isequal(v0[v16,v15],Inf)
                    v5[v15,v16] <<Finch.initwrite(Inf)>>= v0[v16,v15]
                end
            end
        end
        v4 .= Inf
        for v17 = 1:v13
            for v18 = 1:v14
                if !isequal(v5[v18,v17],Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= v5[v18,v17]
                end
            end
        end
        return v1,v4,v2,v3,v0
    end
end)

# block kernel 52
# arguments: ##G_T#109_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#131 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#109_stored#111, #D_prev#40, #G_T#109, #G_stored#112, #changed#131, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_989c75bb41904471af27765ee39e726e(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 53
# arguments: #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#109_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#40_prev#132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#40_prev#132, ##G_T#109_stored#111, #D_new_prev#138, #D_prev#40, #G_T#109, #G_stored#112, #active#41, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v11 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ff9e3f0d49174e5e9cca7a91d331396a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19)
        v7 .= Inf
        for v20 = 1:v10
            v7[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        v8 .= Inf
        for v21 = 1:v11
            v8[v21] <<Finch.initwrite(Inf)>>= v1[v21]
        end
        v9 .= Inf
        for v22 = 1:v10
            if !isequal(ifelse(!isequal(v0[v22],v2[v22]),v2[v22],Inf),Inf)
                v9[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v2[v22]),v2[v22],Inf)
            end
        end
        for v23 = 1:v19
            if !isequal(v9[v23],Inf)
                v0[v23] := v2[v23]
            end
        end
        return v7,v3,v8,v0,v4,v5,v9,v2,v6
    end
end)

# block kernel 54
# arguments: #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#41_stored#110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#109_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#40_prev#132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#114 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#40_prev#132, ##G_T#109_stored#111, #D_new_prev#138, #D_prev#40, #G_T#109, #G_stored#112, #active#41, #push_pull_condition#115, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9a7feb016eac47feb3f2ea907c66972f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v5,v2,v6,v7,v0,v4,v8,v12,v9,v3
    end
end)

# block kernel 55
# arguments: #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#40_prev#132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#109_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2697 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#40_prev#132, ##G_T#109_stored#111, #D_new_prev#138, #D_prev#40, #G_T#109, #G_stored#112, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.ShortCircuitScalar{Inf, Float64}()
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_54507d14494a41c4af58fb335697699e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        for v21 = 1:v12
            v10 .= Inf
            for v22 = 1:v11
                v10[] <<min>>= (v0[Finch.follow(v22)] + v1[v22,v21])
            end
            v9[v21] <<min>>= v10[]
        end
        return v2,v3,v4,v5,v1,v6,v7,v9,v8
    end
end)

# block kernel 56
# arguments: #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#40_prev#132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#109_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#40_prev#132, ##G_T#109_stored#111, #D_new_prev#138, #D_prev#40, #G_T#109, #G_stored#112, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_33d1ced3a0f541029695ed5c99ba579c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v20 = 1:v10
            if !isequal(v0[v20],Inf)
                for v21 = 1:v12
                    v9[v21] <<min>>= (v0[v20] + v1[v21,v20])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1
    end
end)

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#40_prev#132 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#109_stored#111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#40_changed#134 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#137 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#140 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#131 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#109_stored#111, #D_prev#40, #G_T#109, #G_stored#112, #changed#131, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_82147f56a2cf4bef9ca1cda2a1ffb2f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v22 = 1:v14
            v0[v22] <<min>>= v1[v22]
        end
        v9 .= false
        for v23 = 1:v15
            v9[] |= !isequal(v2[v23],v3[v23])
        end
        v10 .= false
        for v24 = 1:v13
            v10[] |= !isequal(v0[v24],v2[v24])
        end
        v11 .= false
        for v25 = 1:v14
            v11[] |= !isequal(v1[v25],v4[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(v9[],v10[]),v11[])
        return v5,v2,v6,v7,v12,v0,v1,v8
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, fill(Bool(true), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))
glam_alloc_10(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1)))
glam_alloc_11(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_11 = glam_pool(typeof(glam_alloc_11(1)))

function sssp(G, source)
    local _init_arg_0, D, _ok_32, _condition_33, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_31, _bucket_17, _remaining_18, _condition_23, __G_T_63_found_116, _G_T_63, __G_T_63_staged_268, _G_stored_66, __G_T_63_stored_65, _G_nonfill_44, __G_T_70_stored_73, _lo_20, _hi_21, _D_frontier_4, _count_19, _condition_22, __D_frontier_4_prev_34, __D_frontier_4_stored_64, _push_pull_cost_67, _push_pull_cost_68, _push_pull_condition_69, _D_reached_5, _short_circuit_480, _active_35, _active_result_45, __active_result_45_stored_71, __D_frontier_4_stored_72, _push_pull_cost_75, _push_pull_cost_76, _push_pull_condition_77, __D_reached_5_new_42, _short_circuit_717, __D_reached_5_merged_43, _G_L_10, _G_H_13, _bucket_24, _remaining_25, _condition_30, _lo_27, _hi_28, _count_26, _condition_29, __D_frontier_4_prev_36, ___G_L_10_T_78_found_119, __G_L_10_T_78, ___G_L_10_T_78_staged_978, __G_L_10_stored_82, __G_L_10_nonfill_58, ___G_L_10_T_78_stored_81, _active_37, _active_result_59, __active_result_59_stored_79, __D_frontier_4_stored_80, _push_pull_cost_83, _push_pull_cost_84, _push_pull_condition_85, __D_reached_5_new_56, _short_circuit_1174, __D_reached_5_merged_57, __D_frontier_4_prev_38, ___G_L_10_T_86_found_122, __G_L_10_T_86, ___G_L_10_T_86_staged_1336, __G_L_10_stored_89, ___G_H_13_T_101_found_125, __G_H_13_T_101, ___G_H_13_T_101_staged_1374, __G_H_13_stored_105, ___G_L_10_T_86_stored_88, __G_H_13_nonfill_54, ___G_H_13_T_101_stored_104, __G_L_10_nonfill_49, ___G_L_10_T_93_stored_96, __D_frontier_4_stored_87, _push_pull_cost_90, _push_pull_cost_91, _push_pull_condition_92, _short_circuit_1764, _active_result_50, __active_result_50_stored_94, __D_frontier_4_stored_95, _push_pull_cost_98, _push_pull_cost_99, _push_pull_condition_100, __D_reached_5_new_47, _short_circuit_2096, __D_reached_5_merged_48, _active_39, _active_result_55, __active_result_55_stored_102, __D_frontier_4_stored_103, _push_pull_cost_106, _push_pull_cost_107, _push_pull_condition_108, __D_reached_5_new_52, _short_circuit_2374, __D_reached_5_merged_53, _changed_141, _D_prev_40, D_new, __G_T_109_found_128, _G_T_109, __G_T_109_staged_2579, _G_stored_112, __G_T_109_stored_111, _changed_131, __D_prev_40_prev_132, _D_new_prev_138, _active_41, __active_41_stored_110, _push_pull_cost_113, _push_pull_cost_114, _push_pull_condition_115, _short_circuit_2697, __D_prev_40_changed_134, _D_changed_137, _D_new_changed_140
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_e84644dc9a7549d7a1a6d4b16cc2ff25(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _ok_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_33 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_33, D, G, ) = kernel_824d345e28494bf3bfc84e6b286a34e3(D, source, G, _ok_32, _condition_33, finch_size(G, 0), finch_size(G, 1))
    _ok_32 = glam_release!(_ok_32, glam_args)
    if _condition_33[]
        _condition_33 = glam_release!(_condition_33, glam_args)
        _total_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_31 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_31, _delta_2, _start_3, D, G, ) = kernel_19d06a12c95a40c8a672c937d98de8bb(G, D, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_31, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_7 = glam_release!(_count_7, glam_args)
        _ok_16 = glam_release!(_ok_16, glam_args)
        _total_6 = glam_release!(_total_6, glam_args)
        if _condition_31[]
            _condition_31 = glam_release!(_condition_31, glam_args)
            _bucket_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_93a1162735fc490199ddc0669b6f5ac6(_delta_2, _start_3, D, G, _bucket_17, _remaining_18, _condition_23)
            _remaining_18 = glam_release!(_remaining_18, glam_args)
            __G_T_63_found_116 = glam_has_transpose(G, (1, 0,))
            if __G_T_63_found_116[]
                __G_T_63_found_116 = glam_release!(__G_T_63_found_116, glam_args)
                _G_T_63 = glam_transpose(G, (1, 0,))
            else
                __G_T_63_found_116 = glam_release!(__G_T_63_found_116, glam_args)
                _G_T_63 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_63_staged_268 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_63, _bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_29c5af2ffb3f46c6843a894e2829f38c(G, _bucket_17, _condition_23, _delta_2, _start_3, D, _G_T_63, __G_T_63_staged_268, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_63_staged_268, 0), finch_size(__G_T_63_staged_268, 1))
                __G_T_63_staged_268 = glam_release!(__G_T_63_staged_268, glam_args)
            end
            _G_stored_66 = glam_dimension_size(G, 1)
            __G_T_63_stored_65 = glam_dimension_size(_G_T_63, 1)
            _G_nonfill_44 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_63_stored_65, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_aaf86c0e775f4eaabb78a4dcc65d005a(G, __G_T_63_stored_65, _G_T_63, _G_stored_66, _bucket_17, _condition_23, _delta_2, _start_3, D, _G_nonfill_44, finch_size(G, 0), finch_size(G, 1))
            __G_T_70_stored_73 = glam_dimension_size(_G_T_63, 1)
            while _condition_23[]
                _condition_23 = glam_release!(_condition_23, glam_args)
                _lo_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_2ef27dd1b29042219bbd341fdb656994(_start_3, _bucket_17, _delta_2, D, __G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, G, _lo_20, _hi_21, _D_frontier_4, _count_19, _condition_22, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                _count_19 = glam_release!(_count_19, glam_args)
                while _condition_22[]
                    _condition_22 = glam_release!(_condition_22, glam_args)
                    __D_frontier_4_prev_34 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_4, 0), ))
                    (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_37eef9a64e7a4769b6278473747e2ded(_D_frontier_4, __G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, __D_frontier_4_prev_34, finch_size(_D_frontier_4, 0))
                    __D_frontier_4_stored_64 = glam_dimension_size(_D_frontier_4, 0)
                    _push_pull_cost_67 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_68 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _push_pull_condition_69, _start_3, D, G, ) = kernel_9d50d448f7a3486db425303409d1929e(_G_T_63, __D_frontier_4_stored_64, __G_T_63_stored_65, G, _G_stored_66, __D_frontier_4_prev_34, __G_T_70_stored_73, _D_frontier_4, _G_nonfill_44, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _push_pull_cost_67, _push_pull_cost_68, _push_pull_condition_69)
                    __D_frontier_4_stored_64 = glam_release!(__D_frontier_4_stored_64, glam_args)
                    _push_pull_cost_67 = glam_release!(_push_pull_cost_67, glam_args)
                    _push_pull_cost_68 = glam_release!(_push_pull_cost_68, glam_args)
                    if _push_pull_condition_69[]
                        _push_pull_condition_69 = glam_release!(_push_pull_condition_69, glam_args)
                        _D_reached_5 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_T_63, 0), ))
                        _short_circuit_480 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_7be5c094112f484fa10d4dc6f1499295(_D_frontier_4, _G_T_63, __D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, _D_reached_5, _short_circuit_480, finch_size(_D_frontier_4, 0), finch_size(_G_T_63, 0))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        _short_circuit_480 = glam_release!(_short_circuit_480, glam_args)
                    else
                        _push_pull_condition_69 = glam_release!(_push_pull_condition_69, glam_args)
                        _D_reached_5 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                        (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_2b1e10ba680344dcb08404c38bb0e5c9(_D_frontier_4, G, __D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _D_reached_5, finch_size(_D_frontier_4, 0), finch_size(G, 1))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                    end
                    _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_5, 0), ))
                    _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_f1d0f3e746704d70ab0ca76d98f2de70(_D_reached_5, _lo_20, _hi_21, D, __D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _start_3, G, _D_frontier_4, _count_19, _condition_22, finch_size(_D_reached_5, 0), finch_size(_D_frontier_4, 0))
                    _count_19 = glam_release!(_count_19, glam_args)
                    while _condition_22[]
                        _condition_22 = glam_release!(_condition_22, glam_args)
                        _active_35 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_4_prev_34, 0), ))
                        _active_result_45 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_G_nonfill_44, 1), ))
                        (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _active_result_45, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_9e755bae0c00427184a3e5822903c21e(__D_frontier_4_prev_34, _D_frontier_4, _G_nonfill_44, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_T_63, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, _active_35, _active_result_45, finch_size(__D_frontier_4_prev_34, 0), finch_size(_G_nonfill_44, 1), finch_size(_active_35, 0))
                        _active_35 = glam_release!(_active_35, glam_args)
                        __active_result_45_stored_71 = glam_dimension_size(_active_result_45, 0)
                        __D_frontier_4_stored_72 = glam_dimension_size(_D_frontier_4, 0)
                        _push_pull_cost_75 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_76 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_77 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _active_result_45, _bucket_17, _delta_2, _hi_21, _lo_20, _push_pull_condition_77, _start_3, D, G, ) = kernel_aa64edb90b134e858b3347468603b5b8(__active_result_45_stored_71, _G_T_63, __D_frontier_4_stored_72, __G_T_70_stored_73, G, _G_stored_66, __D_frontier_4_prev_34, __G_T_63_stored_65, _D_frontier_4, _D_reached_5, _G_nonfill_44, _active_result_45, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _push_pull_cost_75, _push_pull_cost_76, _push_pull_condition_77)
                        __D_frontier_4_stored_72 = glam_release!(__D_frontier_4_stored_72, glam_args)
                        __active_result_45_stored_71 = glam_release!(__active_result_45_stored_71, glam_args)
                        _push_pull_cost_75 = glam_release!(_push_pull_cost_75, glam_args)
                        _push_pull_cost_76 = glam_release!(_push_pull_cost_76, glam_args)
                        if _push_pull_condition_77[]
                            _push_pull_condition_77 = glam_release!(_push_pull_condition_77, glam_args)
                            __D_reached_5_new_42 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_45, 0), ))
                            _short_circuit_717 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_4_prev_34, __D_reached_5_new_42, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _active_result_45, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_f2e01034dbb34dcb96e37f2a5c057c78(_active_result_45, _D_frontier_4, _G_T_63, __D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, __D_reached_5_new_42, _short_circuit_717, finch_size(_active_result_45, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            _short_circuit_717 = glam_release!(_short_circuit_717, glam_args)
                        else
                            _push_pull_condition_77 = glam_release!(_push_pull_condition_77, glam_args)
                            __D_reached_5_new_42 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_45, 0), ))
                            (__D_frontier_4_prev_34, __D_reached_5_new_42, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _active_result_45, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_caee75bc665a476e90f53a7f7c9197ed(_active_result_45, _D_frontier_4, G, __D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, __D_reached_5_new_42, finch_size(_active_result_45, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        end
                        __D_reached_5_merged_43 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_45, 0), ))
                        _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_45, 0), ))
                        _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_5, glam_args)
                        (__D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _D_frontier_4, _D_reached_5, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_bc856dd077ae40e3b257d441c93e0d04(_active_result_45, __D_reached_5_new_42, _D_reached_5, _lo_20, _hi_21, D, __D_frontier_4_prev_34, __G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _delta_2, _start_3, G, __D_reached_5_merged_43, _D_frontier_4, _count_19, _condition_22, finch_size(_active_result_45, 0), finch_size(__D_reached_5_merged_43, 0), finch_size(_D_frontier_4, 0))
                        __D_reached_5_new_42 = glam_release!(__D_reached_5_new_42, glam_args)
                        _active_result_45 = glam_release!(_active_result_45, glam_args)
                        _count_19 = glam_release!(_count_19, glam_args)
                    end
                    _condition_22 = glam_release!(_condition_22, glam_args)
                    break
                end
                _condition_22 = glam_release!(_condition_22, glam_args)
                _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, _bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_9be4af82b740461c914ee95e2d307fcc(_bucket_17, D, _start_3, _delta_2, __G_T_63_stored_65, __G_T_70_stored_73, _G_T_63, _G_nonfill_44, _G_stored_66, G, _remaining_18, _condition_23, finch_size(D, 0))
                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                _hi_21 = glam_release!(_hi_21, glam_args)
                _lo_20 = glam_release!(_lo_20, glam_args)
                _remaining_18 = glam_release!(_remaining_18, glam_args)
            end
            _condition_23 = glam_release!(_condition_23, glam_args)
            __G_T_63_stored_65 = glam_release!(__G_T_63_stored_65, glam_args)
            __G_T_70_stored_73 = glam_release!(__G_T_70_stored_73, glam_args)
            _G_T_63 = glam_release!(_G_T_63, glam_args)
            _G_nonfill_44 = glam_release!(_G_nonfill_44, glam_args)
            _G_stored_66 = glam_release!(_G_stored_66, glam_args)
            _bucket_17 = glam_release!(_bucket_17, glam_args)
            _delta_2 = glam_release!(_delta_2, glam_args)
            _start_3 = glam_release!(_start_3, glam_args)
        else
            _condition_31 = glam_release!(_condition_31, glam_args)
            _G_L_10 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_24 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_ed4cc566fe3c4870ae0335f5c8b041c7(_delta_2, G, _start_3, D, _G_L_10, _G_H_13, _bucket_24, _remaining_25, _condition_30, finch_size(G, 0), finch_size(G, 1))
            _remaining_25 = glam_release!(_remaining_25, glam_args)
            while _condition_30[]
                _condition_30 = glam_release!(_condition_30, glam_args)
                _lo_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_28 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_fda44884a73843e0a8b15627d015762f(_start_3, _bucket_24, _delta_2, D, _G_H_13, _G_L_10, _lo_27, _hi_28, _D_frontier_4, _count_26, _condition_29, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                _count_26 = glam_release!(_count_26, glam_args)
                while _condition_29[]
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    __D_frontier_4_prev_36 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_4, 0), ))
                    _D_reached_5 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_4, 0), ))
                    _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_4_prev_36, _D_frontier_4 = _D_frontier_4, __D_frontier_4_prev_36
                    (__D_frontier_4_prev_36, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_02c18c56fa0c475d9e095535cbc37c00(_D_frontier_4, _G_L_10, _lo_27, _hi_28, D, _G_H_13, _bucket_24, _delta_2, _start_3, __D_frontier_4_prev_36, _D_reached_5, _count_26, _condition_29, finch_size(_D_frontier_4, 0), finch_size(_G_L_10, 1), finch_size(__D_frontier_4_prev_36, 0), finch_size(_D_reached_5, 0))
                    _count_26 = glam_release!(_count_26, glam_args)
                    ___G_L_10_T_78_found_119 = glam_has_transpose(_G_L_10, (1, 0,))
                    if ___G_L_10_T_78_found_119[]
                        ___G_L_10_T_78_found_119 = glam_release!(___G_L_10_T_78_found_119, glam_args)
                        __G_L_10_T_78 = glam_transpose(_G_L_10, (1, 0,))
                    else
                        ___G_L_10_T_78_found_119 = glam_release!(___G_L_10_T_78_found_119, glam_args)
                        __G_L_10_T_78 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_10, 1), finch_size(_G_L_10, 0), ))
                        ___G_L_10_T_78_staged_978 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_10, 1), finch_size(_G_L_10, 0), ))
                        (__D_frontier_4_prev_36, __G_L_10_T_78, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_026bc7ef5cd943bcb0b129895253dddb(_G_L_10, __D_frontier_4_prev_36, _D_frontier_4, _D_reached_5, _G_H_13, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, __G_L_10_T_78, ___G_L_10_T_78_staged_978, finch_size(_G_L_10, 0), finch_size(_G_L_10, 1), finch_size(___G_L_10_T_78_staged_978, 0), finch_size(___G_L_10_T_78_staged_978, 1))
                        ___G_L_10_T_78_staged_978 = glam_release!(___G_L_10_T_78_staged_978, glam_args)
                    end
                    __G_L_10_stored_82 = glam_dimension_size(_G_L_10, 1)
                    __G_L_10_nonfill_58 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_10, 0), finch_size(_G_L_10, 1), ))
                    (__D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_d02c82c1ac4e4b4cbba5ef70a12fdd80(_G_L_10, __D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_stored_82, _D_frontier_4, _D_reached_5, _G_H_13, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, __G_L_10_nonfill_58, finch_size(_G_L_10, 0), finch_size(_G_L_10, 1))
                    ___G_L_10_T_78_stored_81 = glam_dimension_size(__G_L_10_T_78, 1)
                    while _condition_29[]
                        _condition_29 = glam_release!(_condition_29, glam_args)
                        _active_37 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_4_prev_36, 0), ))
                        _active_result_59 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_10_nonfill_58, 1), ))
                        (___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_59, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_c128b27c536940c3b759d5d8772ffe0f(__D_frontier_4_prev_36, _D_frontier_4, __G_L_10_nonfill_58, ___G_L_10_T_78_stored_81, __G_L_10_T_78, __G_L_10_stored_82, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_37, _active_result_59, finch_size(__D_frontier_4_prev_36, 0), finch_size(__G_L_10_nonfill_58, 1), finch_size(_active_37, 0))
                        _active_37 = glam_release!(_active_37, glam_args)
                        __active_result_59_stored_79 = glam_dimension_size(_active_result_59, 0)
                        __D_frontier_4_stored_80 = glam_dimension_size(_D_frontier_4, 0)
                        _push_pull_cost_83 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_84 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_85 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_59, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_85, _start_3, D, ) = kernel_fc516e2db5a24ce5a92242d44bc5c70f(__active_result_59_stored_79, __G_L_10_T_78, __D_frontier_4_stored_80, ___G_L_10_T_78_stored_81, _G_L_10, __G_L_10_stored_82, __D_frontier_4_prev_36, __G_L_10_nonfill_58, _D_frontier_4, _D_reached_5, _G_H_13, _active_result_59, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_cost_83, _push_pull_cost_84, _push_pull_condition_85)
                        __D_frontier_4_stored_80 = glam_release!(__D_frontier_4_stored_80, glam_args)
                        __active_result_59_stored_79 = glam_release!(__active_result_59_stored_79, glam_args)
                        _push_pull_cost_83 = glam_release!(_push_pull_cost_83, glam_args)
                        _push_pull_cost_84 = glam_release!(_push_pull_cost_84, glam_args)
                        if _push_pull_condition_85[]
                            _push_pull_condition_85 = glam_release!(_push_pull_condition_85, glam_args)
                            __D_reached_5_new_56 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_59, 0), ))
                            _short_circuit_1174 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __D_reached_5_new_56, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_reached_5, _G_H_13, _G_L_10, _active_result_59, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_40ad3f5a04b949809f2d0cffda6baa12(_active_result_59, _D_frontier_4, __G_L_10_T_78, ___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_56, _short_circuit_1174, finch_size(_active_result_59, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            _short_circuit_1174 = glam_release!(_short_circuit_1174, glam_args)
                        else
                            _push_pull_condition_85 = glam_release!(_push_pull_condition_85, glam_args)
                            __D_reached_5_new_56 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_59, 0), ))
                            (___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __D_reached_5_new_56, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_reached_5, _G_H_13, _G_L_10, _active_result_59, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_5ff084a5ed9a496aa1faf6b56e3d08f9(_active_result_59, _D_frontier_4, _G_L_10, ___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_56, finch_size(_active_result_59, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        end
                        __D_reached_5_merged_57 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_59, 0), ))
                        _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_59, 0), ))
                        _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_5, glam_args)
                        (___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_2ec5349b9f494cc482cd7ce90b5227a6(_active_result_59, __D_reached_5_new_56, _D_reached_5, _lo_27, _hi_28, D, ___G_L_10_T_78_stored_81, __D_frontier_4_prev_36, __G_L_10_T_78, __G_L_10_nonfill_58, __G_L_10_stored_82, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, __D_reached_5_merged_57, _D_frontier_4, _count_26, _condition_29, finch_size(_active_result_59, 0), finch_size(__D_reached_5_merged_57, 0), finch_size(_D_frontier_4, 0))
                        __D_reached_5_new_56 = glam_release!(__D_reached_5_new_56, glam_args)
                        _active_result_59 = glam_release!(_active_result_59, glam_args)
                        _count_26 = glam_release!(_count_26, glam_args)
                    end
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    break
                end
                _condition_29 = glam_release!(_condition_29, glam_args)
                _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _D_reached_5 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_4_prev_38, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_4305c65dd9554005bf506fec4cdea10c(D, _lo_27, _hi_28, _G_H_13, _bucket_24, _start_3, _delta_2, _G_L_10, _D_frontier_4, _D_reached_5, _remaining_25, _condition_30, finch_size(D, 0), finch_size(_G_H_13, 1), finch_size(_D_frontier_4, 0), finch_size(_D_reached_5, 0))
                _hi_28 = glam_release!(_hi_28, glam_args)
                _lo_27 = glam_release!(_lo_27, glam_args)
                _remaining_25 = glam_release!(_remaining_25, glam_args)
                ___G_L_10_T_86_found_122 = glam_has_transpose(_G_L_10, (1, 0,))
                if ___G_L_10_T_86_found_122[]
                    ___G_L_10_T_86_found_122 = glam_release!(___G_L_10_T_86_found_122, glam_args)
                    __G_L_10_T_86 = glam_transpose(_G_L_10, (1, 0,))
                else
                    ___G_L_10_T_86_found_122 = glam_release!(___G_L_10_T_86_found_122, glam_args)
                    __G_L_10_T_86 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_10, 1), finch_size(_G_L_10, 0), ))
                    ___G_L_10_T_86_staged_1336 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_10, 1), finch_size(_G_L_10, 0), ))
                    (__D_frontier_4_prev_38, __G_L_10_T_86, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_8c9e075607fe45619c047612b227323e(_G_L_10, __D_frontier_4_prev_38, _D_reached_5, _G_H_13, _bucket_24, _condition_30, _delta_2, _start_3, D, __G_L_10_T_86, ___G_L_10_T_86_staged_1336, finch_size(_G_L_10, 0), finch_size(_G_L_10, 1), finch_size(___G_L_10_T_86_staged_1336, 0), finch_size(___G_L_10_T_86_staged_1336, 1))
                    ___G_L_10_T_86_staged_1336 = glam_release!(___G_L_10_T_86_staged_1336, glam_args)
                end
                __G_L_10_stored_89 = glam_dimension_size(_G_L_10, 1)
                ___G_H_13_T_101_found_125 = glam_has_transpose(_G_H_13, (1, 0,))
                if ___G_H_13_T_101_found_125[]
                    ___G_H_13_T_101_found_125 = glam_release!(___G_H_13_T_101_found_125, glam_args)
                    __G_H_13_T_101 = glam_transpose(_G_H_13, (1, 0,))
                else
                    ___G_H_13_T_101_found_125 = glam_release!(___G_H_13_T_101_found_125, glam_args)
                    __G_H_13_T_101 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_13, 1), finch_size(_G_H_13, 0), ))
                    ___G_H_13_T_101_staged_1374 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13, 1), finch_size(_G_H_13, 0), ))
                    (__D_frontier_4_prev_38, __G_H_13_T_101, __G_L_10_T_86, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_99e342b06c164b48885fbe14ad65bfa6(_G_H_13, __D_frontier_4_prev_38, __G_L_10_T_86, __G_L_10_stored_89, _D_reached_5, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, __G_H_13_T_101, ___G_H_13_T_101_staged_1374, finch_size(_G_H_13, 0), finch_size(_G_H_13, 1), finch_size(___G_H_13_T_101_staged_1374, 0), finch_size(___G_H_13_T_101_staged_1374, 1))
                    ___G_H_13_T_101_staged_1374 = glam_release!(___G_H_13_T_101_staged_1374, glam_args)
                end
                __G_H_13_stored_105 = glam_dimension_size(_G_H_13, 1)
                ___G_L_10_T_86_stored_88 = glam_dimension_size(__G_L_10_T_86, 1)
                __G_H_13_nonfill_54 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_H_13, 0), finch_size(_G_H_13, 1), ))
                (___G_L_10_T_86_stored_88, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_8a3b3a8fe3364ebbbd8eef2948f1ca0c(_G_H_13, ___G_L_10_T_86_stored_88, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_stored_89, _D_reached_5, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, __G_H_13_nonfill_54, finch_size(_G_H_13, 0), finch_size(_G_H_13, 1))
                ___G_H_13_T_101_stored_104 = glam_dimension_size(__G_H_13_T_101, 1)
                __G_L_10_nonfill_49 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_10, 0), finch_size(_G_L_10, 1), ))
                (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_ce3c32f147d64fd9a77f11e0e4c9c6ef(_G_L_10, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_stored_89, _D_reached_5, _G_H_13, _bucket_24, _condition_30, _delta_2, _start_3, D, __G_L_10_nonfill_49, finch_size(_G_L_10, 0), finch_size(_G_L_10, 1))
                ___G_L_10_T_93_stored_96 = glam_dimension_size(__G_L_10_T_86, 1)
                while _condition_30[]
                    _condition_30 = glam_release!(_condition_30, glam_args)
                    _lo_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_28 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_800b0d258a1746e78b82f3dfcf968db1(_start_3, _bucket_24, _delta_2, D, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _lo_27, _hi_28, _D_frontier_4, _count_26, _condition_29, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                    _count_26 = glam_release!(_count_26, glam_args)
                    while _condition_29[]
                        _condition_29 = glam_release!(_condition_29, glam_args)
                        __D_frontier_4_prev_36 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_4, 0), ))
                        (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_359bba6f80ea4bbab724d1e0961a10be(_D_frontier_4, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_frontier_4_prev_36, finch_size(_D_frontier_4, 0))
                        _D_reached_5 = glam_release!(_D_reached_5, glam_args)
                        __D_frontier_4_stored_87 = glam_dimension_size(_D_frontier_4, 0)
                        _push_pull_cost_90 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_91 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_92 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_92, _start_3, D, ) = kernel_d475cd28a95646509dfc6c83af37eb08(__G_L_10_T_86, __D_frontier_4_stored_87, ___G_L_10_T_86_stored_88, _G_L_10, __G_L_10_stored_89, ___G_H_13_T_101_stored_104, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_nonfill_49, _D_frontier_4, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_cost_90, _push_pull_cost_91, _push_pull_condition_92)
                        __D_frontier_4_stored_87 = glam_release!(__D_frontier_4_stored_87, glam_args)
                        _push_pull_cost_90 = glam_release!(_push_pull_cost_90, glam_args)
                        _push_pull_cost_91 = glam_release!(_push_pull_cost_91, glam_args)
                        if _push_pull_condition_92[]
                            _push_pull_condition_92 = glam_release!(_push_pull_condition_92, glam_args)
                            _D_reached_5 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__G_L_10_T_86, 0), ))
                            _short_circuit_1764 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_1d34793ffeee4badaa6423eb5aaa8b99(_D_frontier_4, __G_L_10_T_86, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_nonfill_49, __G_L_10_stored_89, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _D_reached_5, _short_circuit_1764, finch_size(_D_frontier_4, 0), finch_size(__G_L_10_T_86, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            _short_circuit_1764 = glam_release!(_short_circuit_1764, glam_args)
                        else
                            _push_pull_condition_92 = glam_release!(_push_pull_condition_92, glam_args)
                            _D_reached_5 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_10, 1), ))
                            (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_ed5a874863d148bbac510b6a105d6ed0(_D_frontier_4, _G_L_10, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _D_reached_5, finch_size(_D_frontier_4, 0), finch_size(_G_L_10, 1))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        end
                        _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_5, 0), ))
                        _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_7c545db32eb24e8d85dd8cfdc537be1e(_D_reached_5, _lo_27, _hi_28, D, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, _D_frontier_4, _count_26, _condition_29, finch_size(_D_reached_5, 0), finch_size(_D_frontier_4, 0))
                        _count_26 = glam_release!(_count_26, glam_args)
                        while _condition_29[]
                            _condition_29 = glam_release!(_condition_29, glam_args)
                            _active_37 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_4_prev_36, 0), ))
                            _active_result_50 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_10_nonfill_49, 1), ))
                            (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_50, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_88025ce5879849f7a793d9ea89a2c512(__D_frontier_4_prev_36, _D_frontier_4, __G_L_10_nonfill_49, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_37, _active_result_50, finch_size(__D_frontier_4_prev_36, 0), finch_size(__G_L_10_nonfill_49, 1), finch_size(_active_37, 0))
                            _active_37 = glam_release!(_active_37, glam_args)
                            __active_result_50_stored_94 = glam_dimension_size(_active_result_50, 0)
                            __D_frontier_4_stored_95 = glam_dimension_size(_D_frontier_4, 0)
                            _push_pull_cost_98 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_99 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_100 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_50, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_100, _start_3, D, ) = kernel_e4c9c2f6ad8444b18720f742e23c29da(__active_result_50_stored_94, __G_L_10_T_86, __D_frontier_4_stored_95, ___G_L_10_T_93_stored_96, _G_L_10, __G_L_10_stored_89, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_nonfill_49, _D_frontier_4, _D_reached_5, _G_H_13, _active_result_50, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_cost_98, _push_pull_cost_99, _push_pull_condition_100)
                            __D_frontier_4_stored_95 = glam_release!(__D_frontier_4_stored_95, glam_args)
                            __active_result_50_stored_94 = glam_release!(__active_result_50_stored_94, glam_args)
                            _push_pull_cost_98 = glam_release!(_push_pull_cost_98, glam_args)
                            _push_pull_cost_99 = glam_release!(_push_pull_cost_99, glam_args)
                            if _push_pull_condition_100[]
                                _push_pull_condition_100 = glam_release!(_push_pull_condition_100, glam_args)
                                __D_reached_5_new_47 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_50, 0), ))
                                _short_circuit_2096 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __D_reached_5_new_47, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _active_result_50, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_61e19d4151fa44fbb4f685a4a27226a4(_active_result_50, _D_frontier_4, __G_L_10_T_86, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_47, _short_circuit_2096, finch_size(_active_result_50, 0), finch_size(_D_frontier_4, 0))
                                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                                _short_circuit_2096 = glam_release!(_short_circuit_2096, glam_args)
                            else
                                _push_pull_condition_100 = glam_release!(_push_pull_condition_100, glam_args)
                                __D_reached_5_new_47 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_50, 0), ))
                                (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __D_reached_5_new_47, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _active_result_50, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_cf42fccbf2144ce4a813f98bbaba5e5b(_active_result_50, _D_frontier_4, _G_L_10, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_47, finch_size(_active_result_50, 0), finch_size(_D_frontier_4, 0))
                                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            end
                            __D_reached_5_merged_48 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_50, 0), ))
                            _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_50, 0), ))
                            _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_5, glam_args)
                            (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_2c8762c333e7496ab4e5bb63863ca0a7(_active_result_50, __D_reached_5_new_47, _D_reached_5, _lo_27, _hi_28, D, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, __D_reached_5_merged_48, _D_frontier_4, _count_26, _condition_29, finch_size(_active_result_50, 0), finch_size(__D_reached_5_merged_48, 0), finch_size(_D_frontier_4, 0))
                            __D_reached_5_new_47 = glam_release!(__D_reached_5_new_47, glam_args)
                            _active_result_50 = glam_release!(_active_result_50, glam_args)
                            _count_26 = glam_release!(_count_26, glam_args)
                        end
                        _condition_29 = glam_release!(_condition_29, glam_args)
                        break
                    end
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    _D_frontier_4 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _active_39 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
                    _active_result_55 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_H_13_nonfill_54, 1), ))
                    (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _start_3, D, ) = kernel_235a7ba197df4e109b0ca99741f75949(D, _lo_27, _hi_28, __D_frontier_4_prev_38, __G_H_13_nonfill_54, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __G_H_13_T_101, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, _D_frontier_4, _active_39, _active_result_55, finch_size(D, 0), finch_size(__D_frontier_4_prev_38, 0), finch_size(__G_H_13_nonfill_54, 1), finch_size(_active_39, 0))
                    _active_39 = glam_release!(_active_39, glam_args)
                    _hi_28 = glam_release!(_hi_28, glam_args)
                    _lo_27 = glam_release!(_lo_27, glam_args)
                    __active_result_55_stored_102 = glam_dimension_size(_active_result_55, 0)
                    __D_frontier_4_stored_103 = glam_dimension_size(_D_frontier_4, 0)
                    _push_pull_cost_106 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_107 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _push_pull_condition_108, _start_3, D, ) = kernel_6bbfad25606c409289716d6422e8653f(__active_result_55_stored_102, __G_H_13_T_101, __D_frontier_4_stored_103, ___G_H_13_T_101_stored_104, _G_H_13, __G_H_13_stored_105, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_nonfill_54, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_frontier_4, _D_reached_5, _G_L_10, _active_result_55, _bucket_24, _delta_2, _start_3, D, _push_pull_cost_106, _push_pull_cost_107, _push_pull_condition_108)
                    __D_frontier_4_stored_103 = glam_release!(__D_frontier_4_stored_103, glam_args)
                    __active_result_55_stored_102 = glam_release!(__active_result_55_stored_102, glam_args)
                    _push_pull_cost_106 = glam_release!(_push_pull_cost_106, glam_args)
                    _push_pull_cost_107 = glam_release!(_push_pull_cost_107, glam_args)
                    if _push_pull_condition_108[]
                        _push_pull_condition_108 = glam_release!(_push_pull_condition_108, glam_args)
                        __D_reached_5_new_52 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_55, 0), ))
                        _short_circuit_2374 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __D_reached_5_new_52, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _start_3, D, ) = kernel_105d64ee7d9b499186aac54ae765b686(_active_result_55, _D_frontier_4, __G_H_13_T_101, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, D, __D_reached_5_new_52, _short_circuit_2374, finch_size(_active_result_55, 0), finch_size(_D_frontier_4, 0))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        _short_circuit_2374 = glam_release!(_short_circuit_2374, glam_args)
                    else
                        _push_pull_condition_108 = glam_release!(_push_pull_condition_108, glam_args)
                        __D_reached_5_new_52 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_55, 0), ))
                        (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __D_reached_5_new_52, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _start_3, D, ) = kernel_775caa4173f543a2995a2c363c0c4c08(_active_result_55, _D_frontier_4, _G_H_13, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_L_10, _bucket_24, _delta_2, _start_3, D, __D_reached_5_new_52, finch_size(_active_result_55, 0), finch_size(_D_frontier_4, 0))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                    end
                    __D_reached_5_merged_53 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_55, 0), ))
                    _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_5, glam_args)
                    (___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_d484a83458f24b4b90bf36547ccfacb2(_active_result_55, __D_reached_5_new_52, _D_reached_5, D, _bucket_24, _start_3, _delta_2, ___G_H_13_T_101_stored_104, ___G_L_10_T_86_stored_88, ___G_L_10_T_93_stored_96, __D_frontier_4_prev_38, __G_H_13_T_101, __G_H_13_nonfill_54, __G_H_13_stored_105, __G_L_10_T_86, __G_L_10_nonfill_49, __G_L_10_stored_89, _G_H_13, _G_L_10, __D_reached_5_merged_53, _remaining_25, _condition_30, finch_size(_active_result_55, 0), finch_size(D, 0), finch_size(__D_reached_5_merged_53, 0))
                    __D_reached_5_new_52 = glam_release!(__D_reached_5_new_52, glam_args)
                    _active_result_55 = glam_release!(_active_result_55, glam_args)
                    _remaining_25 = glam_release!(_remaining_25, glam_args)
                end
                _condition_30 = glam_release!(_condition_30, glam_args)
                break
            end
            _condition_30 = glam_release!(_condition_30, glam_args)
            _G_H_13 = glam_release!(_G_H_13, glam_args)
            _G_L_10 = glam_release!(_G_L_10, glam_args)
            _bucket_24 = glam_release!(_bucket_24, glam_args)
            _delta_2 = glam_release!(_delta_2, glam_args)
            _start_3 = glam_release!(_start_3, glam_args)
        end
    else
        _condition_33 = glam_release!(_condition_33, glam_args)
        _changed_141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_141, D, G, ) = kernel_22201cb091824ced8f2ab086c55caf3c(D, G, _changed_141)
        while _changed_141[]
            _changed_141 = glam_release!(_changed_141, glam_args)
            _D_prev_40 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            (_D_prev_40, D, D_new, G, ) = kernel_d71c9ddc3a264e2d98ac241265ecdf99(D, G, _D_prev_40, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            __G_T_109_found_128 = glam_has_transpose(G, (1, 0,))
            if __G_T_109_found_128[]
                __G_T_109_found_128 = glam_release!(__G_T_109_found_128, glam_args)
                _G_T_109 = glam_transpose(G, (1, 0,))
            else
                __G_T_109_found_128 = glam_release!(__G_T_109_found_128, glam_args)
                _G_T_109 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_109_staged_2579 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_40, _G_T_109, D, D_new, G, ) = kernel_58b8dc4d85754b4988130f902d10ef5a(G, _D_prev_40, D, D_new, _G_T_109, __G_T_109_staged_2579, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_109_staged_2579, 0), finch_size(__G_T_109_staged_2579, 1))
                __G_T_109_staged_2579 = glam_release!(__G_T_109_staged_2579, glam_args)
            end
            _G_stored_112 = glam_dimension_size(G, 1)
            __G_T_109_stored_111 = glam_dimension_size(_G_T_109, 1)
            _changed_131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_109_stored_111, _D_prev_40, _G_T_109, _G_stored_112, _changed_131, D, D_new, G, ) = kernel_989c75bb41904471af27765ee39e726e(__G_T_109_stored_111, _D_prev_40, _G_T_109, _G_stored_112, D, D_new, G, _changed_131)
            while _changed_131[]
                _changed_131 = glam_release!(_changed_131, glam_args)
                __D_prev_40_prev_132 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(_D_prev_40, 0), ))
                _D_new_prev_138 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D_new, 0), ))
                _active_41 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_prev_40, 0), ))
                (__D_prev_40_prev_132, __G_T_109_stored_111, _D_new_prev_138, _D_prev_40, _G_T_109, _G_stored_112, _active_41, D, G, ) = kernel_ff9e3f0d49174e5e9cca7a91d331396a(_D_prev_40, D_new, D, __G_T_109_stored_111, _G_T_109, _G_stored_112, G, __D_prev_40_prev_132, _D_new_prev_138, _active_41, finch_size(_D_prev_40, 0), finch_size(D_new, 0), finch_size(_active_41, 0))
                D_new = glam_release!(D_new, glam_args)
                __active_41_stored_110 = glam_dimension_size(_active_41, 0)
                _push_pull_cost_113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_114 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_40_prev_132, __G_T_109_stored_111, _D_new_prev_138, _D_prev_40, _G_T_109, _G_stored_112, _active_41, _push_pull_condition_115, D, G, ) = kernel_9a7feb016eac47feb3f2ea907c66972f(_G_T_109, __active_41_stored_110, __G_T_109_stored_111, G, _G_stored_112, __D_prev_40_prev_132, _D_new_prev_138, _D_prev_40, _active_41, D, _push_pull_cost_113, _push_pull_cost_114, _push_pull_condition_115)
                __active_41_stored_110 = glam_release!(__active_41_stored_110, glam_args)
                _push_pull_cost_113 = glam_release!(_push_pull_cost_113, glam_args)
                _push_pull_cost_114 = glam_release!(_push_pull_cost_114, glam_args)
                if _push_pull_condition_115[]
                    _push_pull_condition_115 = glam_release!(_push_pull_condition_115, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(_G_T_109, 0), ))
                    _short_circuit_2697 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_prev_40_prev_132, __G_T_109_stored_111, _D_new_prev_138, _D_prev_40, _G_T_109, _G_stored_112, D, D_new, G, ) = kernel_54507d14494a41c4af58fb335697699e(_active_41, _G_T_109, __D_prev_40_prev_132, __G_T_109_stored_111, _D_new_prev_138, _D_prev_40, _G_stored_112, D, G, D_new, _short_circuit_2697, finch_size(_active_41, 0), finch_size(_G_T_109, 0))
                    _active_41 = glam_release!(_active_41, glam_args)
                    _short_circuit_2697 = glam_release!(_short_circuit_2697, glam_args)
                else
                    _push_pull_condition_115 = glam_release!(_push_pull_condition_115, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(G, 1), ))
                    (__D_prev_40_prev_132, __G_T_109_stored_111, _D_new_prev_138, _D_prev_40, _G_T_109, _G_stored_112, D, D_new, G, ) = kernel_33d1ced3a0f541029695ed5c99ba579c(_active_41, G, __D_prev_40_prev_132, __G_T_109_stored_111, _D_new_prev_138, _D_prev_40, _G_T_109, _G_stored_112, D, D_new, finch_size(_active_41, 0), finch_size(G, 1))
                    _active_41 = glam_release!(_active_41, glam_args)
                end
                __D_prev_40_changed_134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_137 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_changed_140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_109_stored_111, _D_prev_40, _G_T_109, _G_stored_112, _changed_131, D, D_new, G, ) = kernel_82147f56a2cf4bef9ca1cda2a1ffb2f4(D, D_new, _D_prev_40, __D_prev_40_prev_132, _D_new_prev_138, __G_T_109_stored_111, _G_T_109, _G_stored_112, G, __D_prev_40_changed_134, _D_changed_137, _D_new_changed_140, _changed_131, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_40, 0))
                __D_prev_40_changed_134 = glam_release!(__D_prev_40_changed_134, glam_args)
                __D_prev_40_prev_132 = glam_release!(__D_prev_40_prev_132, glam_args)
                _D_changed_137 = glam_release!(_D_changed_137, glam_args)
                _D_new_changed_140 = glam_release!(_D_new_changed_140, glam_args)
                _D_new_prev_138 = glam_release!(_D_new_prev_138, glam_args)
            end
            _changed_131 = glam_release!(_changed_131, glam_args)
            break
        end
        _changed_141 = glam_release!(_changed_141, glam_args)
    end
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
