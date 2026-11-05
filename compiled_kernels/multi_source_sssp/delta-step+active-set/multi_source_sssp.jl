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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#18622 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18623 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18623, D, G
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
    Finch.@finch_kernel function kernel_56a21e0705c447bc95f6b8e9ebe77e7e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#18606 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18621 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18621, #delta#18592, #start#18593, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_85b685dec94c4dfcbdda7c45411d4114(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4 .= true
        for v12 = 1:v8
            for v13 = 1:v9
                v4[] &= Finch.or(isequal(v1[v13,v12],Inf),!((v2[] <= v1[v13,v12])))
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18607 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18608 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18613 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#18635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_nonfill#18635, #bucket#18607, #condition#18613, #delta#18592, #start#18593, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_de7390aabaf14d269cdd052b8f7c438d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        v7 .= false
        for v14 = 1:v8
            for v15 = 1:v9
                if !isequal(!isequal(v0[v15,v14],Inf),false)
                    v7[v15,v14] <<Finch.initwrite(false)>>= !isequal(v0[v15,v14],Inf)
                end
            end
        end
        return v7,v4,v6,v1,v2,v3,v0
    end
end)

# block kernel 3
# arguments: #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18607 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#18635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18609 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18612 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#18594, #G_nonfill#18635, #bucket#18607, #condition#18612, #delta#18592, #hi#18611, #lo#18610, #start#18593, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_4197cc6ac94d48c49cc62e010e3a8baf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 4
# arguments: #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#18635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#18607 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#18594_prev#18624 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18609 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18612 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18624, #D_frontier#18594, #D_reached#18595, #G_nonfill#18635, #bucket#18607, #condition#18612, #delta#18592, #hi#18611, #lo#18610, #start#18593, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7b1f3e7681f54274b835a1c95521a849(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v21,v22,v23,v24)
        v10 .= Inf
        for v25 = 1:v21
            for v26 = 1:v22
                if !isequal(v9[v26,v25],Inf)
                    for v27 = 1:v16
                        if !isequal((v9[v26,v25] + v1[v27,v26]),Inf)
                            v10[v27,v25] <<min>>= (v9[v26,v25] + v1[v27,v26])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v28 = 1:v23
            for v29 = 1:v24
                if !isequal(ifelse(Finch.and(Finch.and((v10[v29,v28] >= v2[]),(v10[v29,v28] < v3[])),!isequal(min(v10[v29,v28],v4[v29,v28]),v4[v29,v28])),v10[v29,v28],Inf),Inf)
                    v0[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v29,v28] >= v2[]),(v10[v29,v28] < v3[])),!isequal(min(v10[v29,v28],v4[v29,v28]),v4[v29,v28])),v10[v29,v28],Inf)
                end
            end
        end
        for v30 = 1:v23
            for v31 = 1:v24
                v4[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v13
            for v33 = 1:v14
                v11[] += !isequal(v0[v33,v32],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v0,v10,v5,v6,v12,v7,v3,v2,v8,v4,v1
    end
end)

# block kernel 5
# arguments: ##D_frontier#18594_prev#18624 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#18635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18607 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18625 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#18636 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#18595_new#18633 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_merged#18634 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18609 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18612 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18624, #D_frontier#18594, #D_reached#18595, #G_nonfill#18635, #bucket#18607, #condition#18612, #delta#18592, #hi#18611, #lo#18610, #start#18593, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v22 = 1
        v29 = 1
        v30 = 1
        v31 = 1
        v32 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_e57412dc503d44bcb4377fff73591d60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v29,v30,v31,v32,v35,v36)
        v11 .= false
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(!isequal(v0[v38,v37],v1[v38,v37]),false)
                    v11[v38,v37] <<Finch.initwrite(false)>>= !isequal(v0[v38,v37],v1[v38,v37])
                end
            end
        end
        for v39 = 1:v29
            for v40 = 1:v30
                if v11[v40,v39]
                    v0[v40,v39] := v1[v40,v39]
                end
            end
        end
        v12 .= false
        for v41 = 1:v29
            for v42 = 1:v30
                if !isequal(v11[v42,v41],false)
                    for v43 = 1:v22
                        if !isequal(Finch.and(v11[v42,v41],v2[v43,v42]),false)
                            v12[v43,v41] |= Finch.and(v11[v42,v41],v2[v43,v42])
                        end
                    end
                end
            end
        end
        v13 .= Inf
        for v44 = 1:v31
            for v45 = 1:v20
                if !isequal(v1[v45,v44],Inf)
                    for v46 = 1:v32
                        if !isequal((ifelse(v12[Finch.follow(v46),v44],0,Inf) + v1[v45,v44] + v3[v46,v45]),Inf)
                            v13[v46,v44] <<min>>= (ifelse(v12[Finch.follow(v46),v44],0,Inf) + v1[v45,v44] + v3[v46,v45])
                        end
                    end
                end
            end
        end
        v14 .= Inf
        for v47 = 1:v31
            for v48 = 1:v32
                if !isequal(ifelse(v12[v48,v47],v13[v48,v47],v4[v48,v47]),Inf)
                    v14[v48,v47] <<Finch.initwrite(Inf)>>= ifelse(v12[v48,v47],v13[v48,v47],v4[v48,v47])
                end
            end
        end
        v1 .= Inf
        for v49 = 1:v35
            for v50 = 1:v36
                if !isequal(ifelse(Finch.and(Finch.and((v14[v50,v49] >= v5[]),(v14[v50,v49] < v6[])),!isequal(min(v14[v50,v49],v7[v50,v49]),v7[v50,v49])),v14[v50,v49],Inf),Inf)
                    v1[v50,v49] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v50,v49] >= v5[]),(v14[v50,v49] < v6[])),!isequal(min(v14[v50,v49],v7[v50,v49]),v7[v50,v49])),v14[v50,v49],Inf)
                end
            end
        end
        for v51 = 1:v35
            for v52 = 1:v36
                v7[v52,v51] <<min>>= v14[v52,v51]
            end
        end
        v15 .= 0
        for v53 = 1:v19
            for v54 = 1:v20
                v15[] += !isequal(v1[v54,v53],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v0,v1,v14,v2,v8,v16,v9,v6,v5,v10,v7,v3
    end
end)

# block kernel 6
# arguments: #bucket#18607 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#18635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18608 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_nonfill#18635, #bucket#18607, #condition#18613, #delta#18592, #start#18593, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_f280dc3dfa894e7dab7dfa5f97ca69fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v0[] += 1
        v6 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v6[] += Finch.and((v1[v15,v14] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15,v14],Inf))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 7
# arguments: #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18615 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#18603, #G_L#18600, #bucket#18614, #condition#18620, #delta#18592, #start#18593, D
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
    Finch.@finch_kernel function kernel_b6e20bf338ff47909b649eff2c5574e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 8
# arguments: #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18616 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18619 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#18594, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18619, #delta#18592, #hi#18618, #lo#18617, #start#18593, D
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
    Finch.@finch_kernel function kernel_3fda83dbf7ae43809a0e986e8aba5d60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 9
# arguments: #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#18594_prev#18626 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18616 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18619 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#18600_nonfill#18651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#18594_prev#18626, ##G_L#18600_nonfill#18651, #D_frontier#18594, #D_reached#18595, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18619, #delta#18592, #hi#18618, #lo#18617, #start#18593, D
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
    Finch.@finch_kernel function kernel_8cb1773878c3481f85c6887d83053256(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v23,v24,v25)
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

# block kernel 10
# arguments: ##D_frontier#18594_prev#18626 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#18600_nonfill#18651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18627 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#18652 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#18595_new#18649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_merged#18650 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18616 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18619 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18626, ##G_L#18600_nonfill#18651, #D_frontier#18594, #D_reached#18595, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18619, #delta#18592, #hi#18618, #lo#18617, #start#18593, D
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
    Finch.@finch_kernel function kernel_298fdd7289dd4d67839844fe16929f25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v32,v33,v34,v35,v38,v39)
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

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#18615 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18620 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_H#18603_nonfill#18647 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#18600_nonfill#18641 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#18594_prev#18628, ##D_reached#18595_last#18630, ##G_H#18603_nonfill#18647, ##G_L#18600_nonfill#18641, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18620, #delta#18592, #start#18593, D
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_b6dd01e47db74b0db4d15029c8b08365(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v8 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(ifelse(Finch.and((v0[v29,v28] >= v1[]),(v0[v29,v28] < v2[])),v0[v29,v28],Inf),Inf)
                    v8[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v29,v28] >= v1[]),(v0[v29,v28] < v2[])),v0[v29,v28],Inf)
                end
            end
        end
        v9 .= Inf
        for v30 = 1:v20
            for v31 = 1:v21
                if !isequal(v8[v31,v30],Inf)
                    for v32 = 1:v17
                        if !isequal((v8[v31,v30] + v3[v32,v31]),Inf)
                            v9[v32,v30] <<min>>= (v8[v31,v30] + v3[v32,v31])
                        end
                    end
                end
            end
        end
        for v33 = 1:v22
            for v34 = 1:v23
                v0[v34,v33] <<min>>= v9[v34,v33]
            end
        end
        v4[] += 1
        v10 .= 0
        for v35 = 1:v14
            for v36 = 1:v15
                v10[] += Finch.and((v0[v36,v35] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v36,v35],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12 .= false
        for v37 = 1:v16
            for v38 = 1:v17
                if !isequal(!isequal(v3[v38,v37],Inf),false)
                    v12[v38,v37] <<Finch.initwrite(false)>>= !isequal(v3[v38,v37],Inf)
                end
            end
        end
        v13 .= false
        for v39 = 1:v18
            for v40 = 1:v19
                if !isequal(!isequal(v7[v40,v39],Inf),false)
                    v13[v40,v39] <<Finch.initwrite(false)>>= !isequal(v7[v40,v39],Inf)
                end
            end
        end
        return v8,v9,v12,v13,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 12
# arguments: #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#18594_prev#18628 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_last#18630 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#18603_nonfill#18647 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#18600_nonfill#18641 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18616 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18619 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18628, ##D_reached#18595_last#18630, ##G_H#18603_nonfill#18647, ##G_L#18600_nonfill#18641, #D_frontier#18594, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18619, #delta#18592, #hi#18618, #lo#18617, #start#18593, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_450d05e6228c4acb91e711325d2ded48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v29,v30)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(ifelse(Finch.and((v3[v32,v31] >= v10[]),(v3[v32,v31] < v11[])),v3[v32,v31],Inf),Inf)
                    v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v32,v31] >= v10[]),(v3[v32,v31] < v11[])),v3[v32,v31],Inf)
                end
            end
        end
        v13 .= 0
        for v33 = 1:v29
            for v34 = 1:v30
                v13[] += !isequal(v12[v34,v33],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v7,v12,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 13
# arguments: #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#18594_prev#18628 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_last#18630 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#18603_nonfill#18647 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#18600_nonfill#18641 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#18594_prev#18626 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18616 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18619 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18626, ##D_frontier#18594_prev#18628, ##D_reached#18595_last#18630, ##G_H#18603_nonfill#18647, ##G_L#18600_nonfill#18641, #D_frontier#18594, #D_reached#18595, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18619, #delta#18592, #hi#18618, #lo#18617, #start#18593, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_c44ab73895804cd8ba6b13ccd299d865(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v33,v34,v35,v36)
        v14 .= Inf
        for v37 = 1:v33
            for v38 = 1:v34
                if !isequal(v13[v38,v37],Inf)
                    for v39 = 1:v20
                        if !isequal((v13[v38,v37] + v1[v39,v38]),Inf)
                            v14[v39,v37] <<min>>= (v13[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v40 = 1:v35
            for v41 = 1:v36
                if !isequal(ifelse(Finch.and(Finch.and((v14[v41,v40] >= v2[]),(v14[v41,v40] < v3[])),!isequal(min(v14[v41,v40],v4[v41,v40]),v4[v41,v40])),v14[v41,v40],Inf),Inf)
                    v0[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v41,v40] >= v2[]),(v14[v41,v40] < v3[])),!isequal(min(v14[v41,v40],v4[v41,v40]),v4[v41,v40])),v14[v41,v40],Inf)
                end
            end
        end
        for v42 = 1:v35
            for v43 = 1:v36
                v4[v43,v42] <<min>>= v14[v43,v42]
            end
        end
        v15 .= 0
        for v44 = 1:v17
            for v45 = 1:v18
                v15[] += !isequal(v0[v45,v44],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v13,v5,v6,v7,v8,v0,v14,v9,v1,v10,v16,v11,v3,v2,v12,v4
    end
end)

# block kernel 14
# arguments: ##D_frontier#18594_prev#18626 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#18600_nonfill#18641 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#18594_prev#18628 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_last#18630 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#18603_nonfill#18647 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18627 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#18642 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#18595_new#18639 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_merged#18640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18616 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18619 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18626, ##D_frontier#18594_prev#18628, ##D_reached#18595_last#18630, ##G_H#18603_nonfill#18647, ##G_L#18600_nonfill#18641, #D_frontier#18594, #D_reached#18595, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18619, #delta#18592, #hi#18618, #lo#18617, #start#18593, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v26 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v44 = 1
        v47 = 1
        v48 = 1
    Finch.@finch_kernel function kernel_8924ad8757e8460699080b3c750384bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26,v41,v42,v43,v44,v47,v48)
        v15 .= false
        for v49 = 1:v21
            for v50 = 1:v22
                if !isequal(!isequal(v0[v50,v49],v1[v50,v49]),false)
                    v15[v50,v49] <<Finch.initwrite(false)>>= !isequal(v0[v50,v49],v1[v50,v49])
                end
            end
        end
        for v51 = 1:v41
            for v52 = 1:v42
                if v15[v52,v51]
                    v0[v52,v51] := v1[v52,v51]
                end
            end
        end
        v16 .= false
        for v53 = 1:v41
            for v54 = 1:v42
                if !isequal(v15[v54,v53],false)
                    for v55 = 1:v26
                        if !isequal(Finch.and(v15[v54,v53],v2[v55,v54]),false)
                            v16[v55,v53] |= Finch.and(v15[v54,v53],v2[v55,v54])
                        end
                    end
                end
            end
        end
        v17 .= Inf
        for v56 = 1:v43
            for v57 = 1:v24
                if !isequal(v1[v57,v56],Inf)
                    for v58 = 1:v44
                        if !isequal((ifelse(v16[Finch.follow(v58),v56],0,Inf) + v1[v57,v56] + v3[v58,v57]),Inf)
                            v17[v58,v56] <<min>>= (ifelse(v16[Finch.follow(v58),v56],0,Inf) + v1[v57,v56] + v3[v58,v57])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v59 = 1:v43
            for v60 = 1:v44
                if !isequal(ifelse(v16[v60,v59],v17[v60,v59],v4[v60,v59]),Inf)
                    v18[v60,v59] <<Finch.initwrite(Inf)>>= ifelse(v16[v60,v59],v17[v60,v59],v4[v60,v59])
                end
            end
        end
        v1 .= Inf
        for v61 = 1:v47
            for v62 = 1:v48
                if !isequal(ifelse(Finch.and(Finch.and((v18[v62,v61] >= v5[]),(v18[v62,v61] < v6[])),!isequal(min(v18[v62,v61],v7[v62,v61]),v7[v62,v61])),v18[v62,v61],Inf),Inf)
                    v1[v62,v61] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v18[v62,v61] >= v5[]),(v18[v62,v61] < v6[])),!isequal(min(v18[v62,v61],v7[v62,v61]),v7[v62,v61])),v18[v62,v61],Inf)
                end
            end
        end
        for v63 = 1:v47
            for v64 = 1:v48
                v7[v64,v63] <<min>>= v18[v64,v63]
            end
        end
        v19 .= 0
        for v65 = 1:v23
            for v66 = 1:v24
                v19[] += !isequal(v1[v66,v65],Inf)
            end
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v0,v8,v9,v10,v2,v1,v18,v11,v3,v12,v20,v13,v6,v5,v14,v7
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#18594_prev#18628 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#18603_nonfill#18647 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#18603 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_last#18630 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#18614 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18593 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#18600_nonfill#18641 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#18600 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#18594 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#18629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#18648 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#18595_new#18645 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#18595_merged#18646 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#18615 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#18594_prev#18628, ##D_reached#18595_last#18630, ##G_H#18603_nonfill#18647, ##G_L#18600_nonfill#18641, #G_H#18603, #G_L#18600, #bucket#18614, #condition#18620, #delta#18592, #start#18593, D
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v24 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v38 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_5b2dc285b4964fd8acc03e7766b0e430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v34,v35,v36,v37,v38,v41,v42)
        v12 .= Inf
        for v43 = 1:v19
            for v44 = 1:v20
                if !isequal(ifelse(Finch.and((v0[v44,v43] >= v1[]),(v0[v44,v43] < v2[])),v0[v44,v43],Inf),Inf)
                    v12[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v44,v43] >= v1[]),(v0[v44,v43] < v2[])),v0[v44,v43],Inf)
                end
            end
        end
        v13 .= false
        for v45 = 1:v21
            for v46 = 1:v22
                if !isequal(!isequal(v3[v46,v45],v12[v46,v45]),false)
                    v13[v46,v45] <<Finch.initwrite(false)>>= !isequal(v3[v46,v45],v12[v46,v45])
                end
            end
        end
        for v47 = 1:v35
            for v48 = 1:v36
                if v13[v48,v47]
                    v3[v48,v47] := v12[v48,v47]
                end
            end
        end
        v14 .= false
        for v49 = 1:v35
            for v50 = 1:v36
                if !isequal(v13[v50,v49],false)
                    for v51 = 1:v24
                        if !isequal(Finch.and(v13[v50,v49],v4[v51,v50]),false)
                            v14[v51,v49] |= Finch.and(v13[v50,v49],v4[v51,v50])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v52 = 1:v37
            for v53 = 1:v34
                if !isequal(v12[v53,v52],Inf)
                    for v54 = 1:v38
                        if !isequal((ifelse(v14[Finch.follow(v54),v52],0,Inf) + v12[v53,v52] + v5[v54,v53]),Inf)
                            v15[v54,v52] <<min>>= (ifelse(v14[Finch.follow(v54),v52],0,Inf) + v12[v53,v52] + v5[v54,v53])
                        end
                    end
                end
            end
        end
        v16 .= Inf
        for v55 = 1:v37
            for v56 = 1:v38
                if !isequal(ifelse(v14[v56,v55],v15[v56,v55],v6[v56,v55]),Inf)
                    v16[v56,v55] <<Finch.initwrite(Inf)>>= ifelse(v14[v56,v55],v15[v56,v55],v6[v56,v55])
                end
            end
        end
        for v57 = 1:v41
            for v58 = 1:v42
                v0[v58,v57] <<min>>= v16[v58,v57]
            end
        end
        v7[] += 1
        v17 .= 0
        for v59 = 1:v19
            for v60 = 1:v20
                v17[] += Finch.and((v0[v60,v59] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v60,v59],Inf))
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v3,v16,v4,v10,v5,v11,v7,v18,v9,v8,v0
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18668, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a70b151a48f94f9eb0bb99db9e7a3bd5(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18631 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18659 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#18631, #changed#18659, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v6 = 1
        v8 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_21266acaad2e4e5ea2c6f1de17da3ac3(v0,v1,v2,v3,v4,v5,v6,v8,v11,v12)
        v2 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                v2[v14,v13] <<Finch.initwrite(Inf)>>= v0[v14,v13]
            end
        end
        v3 .= Inf
        for v15 = 1:v5
            for v16 = 1:v6
                if !isequal(v0[v16,v15],Inf)
                    for v17 = 1:v8
                        v3[v17,v15] <<min>>= (v0[v16,v15] + v1[v17,v16])
                    end
                end
            end
        end
        for v18 = 1:v11
            for v19 = 1:v12
                v0[v19,v18] <<min>>= v3[v19,v18]
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v2,v4,v0,v1
    end
end)

# block kernel 18
# arguments: #D_prev#18631 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18631_prev#18660 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18632 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18631_changed#18663 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#18667 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#18659 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#18631, #changed#18659, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_1da33b0e87d84e269ceecdd66f79aaaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18,v19,v20)
        v3 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v3[v22,v21] <<Finch.initwrite(Inf)>>= v0[v22,v21]
            end
        end
        v4 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                if !isequal(ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf),Inf)
                    v4[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf)
                end
            end
        end
        for v25 = 1:v17
            for v26 = 1:v18
                if !isequal(v4[v26,v25],Inf)
                    v0[v26,v25] := v1[v26,v25]
                end
            end
        end
        v5 .= Inf
        for v27 = 1:v17
            for v28 = 1:v18
                if !isequal(v4[v28,v27],Inf)
                    for v29 = 1:v14
                        v5[v29,v27] <<min>>= (v4[v28,v27] + v2[v29,v28])
                    end
                end
            end
        end
        for v30 = 1:v19
            for v31 = 1:v20
                v1[v31,v30] <<min>>= v5[v31,v30]
            end
        end
        v6 .= false
        for v32 = 1:v9
            for v33 = 1:v10
                v6[] |= !isequal(v0[v33,v32],v3[v33,v32])
            end
        end
        v7 .= false
        for v34 = 1:v11
            for v35 = 1:v12
                v7[] |= !isequal(v1[v35,v34],v0[v35,v34])
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= Finch.or(v6[],v7[])
        return v0,v8,v1,v2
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_18622, _condition_18623, _delta_18592, _start_18593, _ok_18606, _condition_18621, _bucket_18607, _remaining_18608, _condition_18613, _G_nonfill_18635, _lo_18610, _hi_18611, _D_frontier_18594, _count_18609, _condition_18612, __D_frontier_18594_prev_18624, _D_reached_18595, _active_18625, _active_result_18636, __D_reached_18595_new_18633, __D_reached_18595_merged_18634, _G_L_18600, _G_H_18603, _bucket_18614, _remaining_18615, _condition_18620, _lo_18617, _hi_18618, _count_18616, _condition_18619, __D_frontier_18594_prev_18626, __G_L_18600_nonfill_18651, _active_18627, _active_result_18652, __D_reached_18595_new_18649, __D_reached_18595_merged_18650, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, __D_frontier_18594_prev_18628, __D_reached_18595_last_18630, _active_result_18642, __D_reached_18595_new_18639, __D_reached_18595_merged_18640, _active_18629, _active_result_18648, __D_reached_18595_new_18645, __D_reached_18595_merged_18646, _changed_18668, _D_prev_18631, D_new, _changed_18659, __D_prev_18631_prev_18660, _active_18632, __D_prev_18631_changed_18663, _D_changed_18667
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_18622 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_18623 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_18623, D, G, ) = kernel_56a21e0705c447bc95f6b8e9ebe77e7e(S, G, D, _ok_18622, _condition_18623, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_18622 = glam_release!(_ok_18622, glam_args)
    if _condition_18623[]
        _condition_18623 = glam_release!(_condition_18623, glam_args)
        _delta_18592 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_18593 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_18606 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_18621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_18621, _delta_18592, _start_18593, D, G, ) = kernel_85b685dec94c4dfcbdda7c45411d4114(D, G, _delta_18592, _start_18593, _ok_18606, _condition_18621, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_18606 = glam_release!(_ok_18606, glam_args)
        if _condition_18621[]
            _condition_18621 = glam_release!(_condition_18621, glam_args)
            _bucket_18607 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18608 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _G_nonfill_18635 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            (_G_nonfill_18635, _bucket_18607, _condition_18613, _delta_18592, _start_18593, D, G, ) = kernel_de7390aabaf14d269cdd052b8f7c438d(G, _delta_18592, _start_18593, D, _bucket_18607, _remaining_18608, _condition_18613, _G_nonfill_18635, finch_size(G, 0), finch_size(G, 1))
            _remaining_18608 = glam_release!(_remaining_18608, glam_args)
            while _condition_18613[]
                _condition_18613 = glam_release!(_condition_18613, glam_args)
                _lo_18610 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18611 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_18594 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18609 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18612 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_18594, _G_nonfill_18635, _bucket_18607, _condition_18612, _delta_18592, _hi_18611, _lo_18610, _start_18593, D, G, ) = kernel_4197cc6ac94d48c49cc62e010e3a8baf(_start_18593, _bucket_18607, _delta_18592, D, _G_nonfill_18635, G, _lo_18610, _hi_18611, _D_frontier_18594, _count_18609, _condition_18612, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1))
                _count_18609 = glam_release!(_count_18609, glam_args)
                while _condition_18612[]
                    _condition_18612 = glam_release!(_condition_18612, glam_args)
                    __D_frontier_18594_prev_18624 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), ))
                    _D_reached_18595 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), ))
                    _count_18609 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18612 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_18594_prev_18624, _D_frontier_18594 = _D_frontier_18594, __D_frontier_18594_prev_18624
                    (__D_frontier_18594_prev_18624, _D_frontier_18594, _D_reached_18595, _G_nonfill_18635, _bucket_18607, _condition_18612, _delta_18592, _hi_18611, _lo_18610, _start_18593, D, G, ) = kernel_7b1f3e7681f54274b835a1c95521a849(_D_frontier_18594, G, _lo_18610, _hi_18611, D, _G_nonfill_18635, _bucket_18607, _delta_18592, _start_18593, __D_frontier_18594_prev_18624, _D_reached_18595, _count_18609, _condition_18612, finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(G, 1), finch_size(__D_frontier_18594_prev_18624, 0), finch_size(__D_frontier_18594_prev_18624, 1), finch_size(_D_reached_18595, 0), finch_size(_D_reached_18595, 1))
                    _count_18609 = glam_release!(_count_18609, glam_args)
                    while _condition_18612[]
                        _condition_18612 = glam_release!(_condition_18612, glam_args)
                        _active_18625 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_18594_prev_18624, 0), finch_size(__D_frontier_18594_prev_18624, 1), ))
                        _active_result_18636 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_18594_prev_18624, 0), finch_size(__D_frontier_18594_prev_18624, 1), ))
                        __D_reached_18595_new_18633 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_18594_prev_18624, 0), finch_size(__D_frontier_18594_prev_18624, 1), ))
                        __D_reached_18595_merged_18634 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_18594_prev_18624, 0), finch_size(__D_frontier_18594_prev_18624, 1), ))
                        _count_18609 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18612 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_18595, glam_args)
                        (__D_frontier_18594_prev_18624, _D_frontier_18594, _D_reached_18595, _G_nonfill_18635, _bucket_18607, _condition_18612, _delta_18592, _hi_18611, _lo_18610, _start_18593, D, G, ) = kernel_e57412dc503d44bcb4377fff73591d60(__D_frontier_18594_prev_18624, _D_frontier_18594, _G_nonfill_18635, G, _D_reached_18595, _lo_18610, _hi_18611, D, _bucket_18607, _delta_18592, _start_18593, _active_18625, _active_result_18636, __D_reached_18595_new_18633, __D_reached_18595_merged_18634, _count_18609, _condition_18612, finch_size(__D_frontier_18594_prev_18624, 0), finch_size(__D_frontier_18594_prev_18624, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(_G_nonfill_18635, 1), finch_size(_active_18625, 0), finch_size(_active_18625, 1), finch_size(_active_result_18636, 0), finch_size(_active_result_18636, 1), finch_size(__D_reached_18595_merged_18634, 0), finch_size(__D_reached_18595_merged_18634, 1))
                        __D_reached_18595_new_18633 = glam_release!(__D_reached_18595_new_18633, glam_args)
                        _active_18625 = glam_release!(_active_18625, glam_args)
                        _active_result_18636 = glam_release!(_active_result_18636, glam_args)
                        _count_18609 = glam_release!(_count_18609, glam_args)
                    end
                    _condition_18612 = glam_release!(_condition_18612, glam_args)
                    break
                end
                _condition_18612 = glam_release!(_condition_18612, glam_args)
                _remaining_18608 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_nonfill_18635, _bucket_18607, _condition_18613, _delta_18592, _start_18593, D, G, ) = kernel_f280dc3dfa894e7dab7dfa5f97ca69fc(_bucket_18607, D, _start_18593, _delta_18592, _G_nonfill_18635, G, _remaining_18608, _condition_18613, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_18594 = glam_release!(_D_frontier_18594, glam_args)
                _hi_18611 = glam_release!(_hi_18611, glam_args)
                _lo_18610 = glam_release!(_lo_18610, glam_args)
                _remaining_18608 = glam_release!(_remaining_18608, glam_args)
            end
            _condition_18613 = glam_release!(_condition_18613, glam_args)
            _G_nonfill_18635 = glam_release!(_G_nonfill_18635, glam_args)
            _bucket_18607 = glam_release!(_bucket_18607, glam_args)
            _delta_18592 = glam_release!(_delta_18592, glam_args)
            _start_18593 = glam_release!(_start_18593, glam_args)
        else
            _condition_18621 = glam_release!(_condition_18621, glam_args)
            _G_L_18600 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_18603 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_18614 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18615 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_18603, _G_L_18600, _bucket_18614, _condition_18620, _delta_18592, _start_18593, D, ) = kernel_b6e20bf338ff47909b649eff2c5574e4(_delta_18592, G, _start_18593, D, _G_L_18600, _G_H_18603, _bucket_18614, _remaining_18615, _condition_18620, finch_size(G, 0), finch_size(G, 1))
            _remaining_18615 = glam_release!(_remaining_18615, glam_args)
            while _condition_18620[]
                _condition_18620 = glam_release!(_condition_18620, glam_args)
                _lo_18617 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18618 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_18594 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_18594, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18619, _delta_18592, _hi_18618, _lo_18617, _start_18593, D, ) = kernel_3fda83dbf7ae43809a0e986e8aba5d60(_start_18593, _bucket_18614, _delta_18592, D, _G_H_18603, _G_L_18600, _lo_18617, _hi_18618, _D_frontier_18594, _count_18616, _condition_18619, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1))
                _count_18616 = glam_release!(_count_18616, glam_args)
                while _condition_18619[]
                    _condition_18619 = glam_release!(_condition_18619, glam_args)
                    __D_frontier_18594_prev_18626 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), ))
                    _D_reached_18595 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), ))
                    _count_18616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_18600_nonfill_18651 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_18600, 0), finch_size(_D_frontier_18594, 1), ))
                    __D_frontier_18594_prev_18626, _D_frontier_18594 = _D_frontier_18594, __D_frontier_18594_prev_18626
                    (__D_frontier_18594_prev_18626, __G_L_18600_nonfill_18651, _D_frontier_18594, _D_reached_18595, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18619, _delta_18592, _hi_18618, _lo_18617, _start_18593, D, ) = kernel_8cb1773878c3481f85c6887d83053256(_D_frontier_18594, _G_L_18600, _lo_18617, _hi_18618, D, _G_H_18603, _bucket_18614, _delta_18592, _start_18593, __D_frontier_18594_prev_18626, _D_reached_18595, _count_18616, _condition_18619, __G_L_18600_nonfill_18651, finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(_G_L_18600, 0), finch_size(_G_L_18600, 1), finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), finch_size(_D_reached_18595, 0), finch_size(_D_reached_18595, 1))
                    _count_18616 = glam_release!(_count_18616, glam_args)
                    while _condition_18619[]
                        _condition_18619 = glam_release!(_condition_18619, glam_args)
                        _active_18627 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                        _active_result_18652 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                        __D_reached_18595_new_18649 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                        __D_reached_18595_merged_18650 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                        _count_18616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_18595, glam_args)
                        (__D_frontier_18594_prev_18626, __G_L_18600_nonfill_18651, _D_frontier_18594, _D_reached_18595, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18619, _delta_18592, _hi_18618, _lo_18617, _start_18593, D, ) = kernel_298fdd7289dd4d67839844fe16929f25(__D_frontier_18594_prev_18626, _D_frontier_18594, __G_L_18600_nonfill_18651, _G_L_18600, _D_reached_18595, _lo_18617, _hi_18618, D, _G_H_18603, _bucket_18614, _delta_18592, _start_18593, _active_18627, _active_result_18652, __D_reached_18595_new_18649, __D_reached_18595_merged_18650, _count_18616, _condition_18619, finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(__G_L_18600_nonfill_18651, 1), finch_size(_active_18627, 0), finch_size(_active_18627, 1), finch_size(_active_result_18652, 0), finch_size(_active_result_18652, 1), finch_size(__D_reached_18595_merged_18650, 0), finch_size(__D_reached_18595_merged_18650, 1))
                        __D_reached_18595_new_18649 = glam_release!(__D_reached_18595_new_18649, glam_args)
                        _active_18627 = glam_release!(_active_18627, glam_args)
                        _active_result_18652 = glam_release!(_active_result_18652, glam_args)
                        _count_18616 = glam_release!(_count_18616, glam_args)
                    end
                    _condition_18619 = glam_release!(_condition_18619, glam_args)
                    break
                end
                _condition_18619 = glam_release!(_condition_18619, glam_args)
                _D_frontier_18594 = glam_release!(_D_frontier_18594, glam_args)
                _D_frontier_18594 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_18595 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_18615 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __G_H_18603_nonfill_18647 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 1), finch_size(D, 1), ))
                __G_L_18600_nonfill_18641 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_18600, 0), finch_size(_G_L_18600, 1), ))
                (__D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18620, _delta_18592, _start_18593, D, ) = kernel_b6dd01e47db74b0db4d15029c8b08365(D, _lo_18617, _hi_18618, _G_H_18603, _bucket_18614, _start_18593, _delta_18592, _G_L_18600, _D_frontier_18594, _D_reached_18595, _remaining_18615, _condition_18620, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_18603, 0), finch_size(_G_H_18603, 1), finch_size(_G_L_18600, 0), finch_size(_G_L_18600, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(_D_reached_18595, 0), finch_size(_D_reached_18595, 1))
                _hi_18618 = glam_release!(_hi_18618, glam_args)
                _lo_18617 = glam_release!(_lo_18617, glam_args)
                _remaining_18615 = glam_release!(_remaining_18615, glam_args)
                while _condition_18620[]
                    _condition_18620 = glam_release!(_condition_18620, glam_args)
                    _lo_18617 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_18618 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_18594 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_18616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _D_frontier_18594, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18619, _delta_18592, _hi_18618, _lo_18617, _start_18593, D, ) = kernel_450d05e6228c4acb91e711325d2ded48(_start_18593, _bucket_18614, _delta_18592, D, __D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _G_H_18603, _G_L_18600, _lo_18617, _hi_18618, _D_frontier_18594, _count_18616, _condition_18619, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1))
                    _count_18616 = glam_release!(_count_18616, glam_args)
                    while _condition_18619[]
                        _condition_18619 = glam_release!(_condition_18619, glam_args)
                        __D_frontier_18594_prev_18626 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), ))
                        _D_reached_18595 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), ))
                        _count_18616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_frontier_18594_prev_18626, _D_frontier_18594 = _D_frontier_18594, __D_frontier_18594_prev_18626
                        (__D_frontier_18594_prev_18626, __D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _D_frontier_18594, _D_reached_18595, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18619, _delta_18592, _hi_18618, _lo_18617, _start_18593, D, ) = kernel_c44ab73895804cd8ba6b13ccd299d865(_D_frontier_18594, _G_L_18600, _lo_18617, _hi_18618, D, __D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _G_H_18603, _bucket_18614, _delta_18592, _start_18593, __D_frontier_18594_prev_18626, _D_reached_18595, _count_18616, _condition_18619, finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(_G_L_18600, 1), finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), finch_size(_D_reached_18595, 0), finch_size(_D_reached_18595, 1))
                        _count_18616 = glam_release!(_count_18616, glam_args)
                        while _condition_18619[]
                            _condition_18619 = glam_release!(_condition_18619, glam_args)
                            _active_18627 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                            _active_result_18642 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                            __D_reached_18595_new_18639 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                            __D_reached_18595_merged_18640 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), ))
                            _count_18616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_18619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_18595, glam_args)
                            (__D_frontier_18594_prev_18626, __D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _D_frontier_18594, _D_reached_18595, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18619, _delta_18592, _hi_18618, _lo_18617, _start_18593, D, ) = kernel_8924ad8757e8460699080b3c750384bc(__D_frontier_18594_prev_18626, _D_frontier_18594, __G_L_18600_nonfill_18641, _G_L_18600, _D_reached_18595, _lo_18617, _hi_18618, D, __D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, _G_H_18603, _bucket_18614, _delta_18592, _start_18593, _active_18627, _active_result_18642, __D_reached_18595_new_18639, __D_reached_18595_merged_18640, _count_18616, _condition_18619, finch_size(__D_frontier_18594_prev_18626, 0), finch_size(__D_frontier_18594_prev_18626, 1), finch_size(_D_frontier_18594, 0), finch_size(_D_frontier_18594, 1), finch_size(__G_L_18600_nonfill_18641, 1), finch_size(_active_18627, 0), finch_size(_active_18627, 1), finch_size(_active_result_18642, 0), finch_size(_active_result_18642, 1), finch_size(__D_reached_18595_merged_18640, 0), finch_size(__D_reached_18595_merged_18640, 1))
                            __D_reached_18595_new_18639 = glam_release!(__D_reached_18595_new_18639, glam_args)
                            _active_18627 = glam_release!(_active_18627, glam_args)
                            _active_result_18642 = glam_release!(_active_result_18642, glam_args)
                            _count_18616 = glam_release!(_count_18616, glam_args)
                        end
                        _condition_18619 = glam_release!(_condition_18619, glam_args)
                        break
                    end
                    _condition_18619 = glam_release!(_condition_18619, glam_args)
                    _D_frontier_18594 = glam_release!(_D_frontier_18594, glam_args)
                    _D_frontier_18594 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_18629 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_result_18648 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_18595_new_18645 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_18595_merged_18646 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_18615 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(__D_reached_18595_last_18630, glam_args)
                    (__D_frontier_18594_prev_18628, __D_reached_18595_last_18630, __G_H_18603_nonfill_18647, __G_L_18600_nonfill_18641, _G_H_18603, _G_L_18600, _bucket_18614, _condition_18620, _delta_18592, _start_18593, D, ) = kernel_5b2dc285b4964fd8acc03e7766b0e430(D, _lo_18617, _hi_18618, __D_frontier_18594_prev_18628, __G_H_18603_nonfill_18647, _G_H_18603, __D_reached_18595_last_18630, _bucket_18614, _start_18593, _delta_18592, __G_L_18600_nonfill_18641, _G_L_18600, _D_frontier_18594, _active_18629, _active_result_18648, __D_reached_18595_new_18645, __D_reached_18595_merged_18646, _remaining_18615, _condition_18620, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_18594_prev_18628, 0), finch_size(__D_frontier_18594_prev_18628, 1), finch_size(__G_H_18603_nonfill_18647, 1), finch_size(_D_frontier_18594, 1), finch_size(_active_18629, 0), finch_size(_active_18629, 1), finch_size(_active_result_18648, 0), finch_size(_active_result_18648, 1), finch_size(__D_reached_18595_merged_18646, 0), finch_size(__D_reached_18595_merged_18646, 1))
                    __D_reached_18595_new_18645 = glam_release!(__D_reached_18595_new_18645, glam_args)
                    _D_frontier_18594 = glam_release!(_D_frontier_18594, glam_args)
                    _active_18629 = glam_release!(_active_18629, glam_args)
                    _active_result_18648 = glam_release!(_active_result_18648, glam_args)
                    _hi_18618 = glam_release!(_hi_18618, glam_args)
                    _lo_18617 = glam_release!(_lo_18617, glam_args)
                    _remaining_18615 = glam_release!(_remaining_18615, glam_args)
                end
                _condition_18620 = glam_release!(_condition_18620, glam_args)
                break
            end
            _condition_18620 = glam_release!(_condition_18620, glam_args)
            _G_H_18603 = glam_release!(_G_H_18603, glam_args)
            _G_L_18600 = glam_release!(_G_L_18600, glam_args)
            _bucket_18614 = glam_release!(_bucket_18614, glam_args)
            _delta_18592 = glam_release!(_delta_18592, glam_args)
            _start_18593 = glam_release!(_start_18593, glam_args)
        end
    else
        _condition_18623 = glam_release!(_condition_18623, glam_args)
        _changed_18668 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_18668, D, G, ) = kernel_a70b151a48f94f9eb0bb99db9e7a3bd5(D, G, _changed_18668)
        while _changed_18668[]
            _changed_18668 = glam_release!(_changed_18668, glam_args)
            _D_prev_18631 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_18659 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_18631, _changed_18659, D, G, ) = kernel_21266acaad2e4e5ea2c6f1de17da3ac3(D, G, _D_prev_18631, D_new, _changed_18659, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            while _changed_18659[]
                _changed_18659 = glam_release!(_changed_18659, glam_args)
                __D_prev_18631_prev_18660 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18631, 0), finch_size(_D_prev_18631, 1), ))
                _active_18632 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_18631, 0), finch_size(_D_prev_18631, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18631, 0), finch_size(_D_prev_18631, 1), ))
                __D_prev_18631_changed_18663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_18667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_18659 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_18631, _changed_18659, D, G, ) = kernel_1da33b0e87d84e269ceecdd66f79aaaa(_D_prev_18631, D, G, __D_prev_18631_prev_18660, _active_18632, D_new, __D_prev_18631_changed_18663, _D_changed_18667, _changed_18659, finch_size(_D_prev_18631, 0), finch_size(_D_prev_18631, 1), finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(_active_18632, 0), finch_size(_active_18632, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                __D_prev_18631_changed_18663 = glam_release!(__D_prev_18631_changed_18663, glam_args)
                __D_prev_18631_prev_18660 = glam_release!(__D_prev_18631_prev_18660, glam_args)
                _D_changed_18667 = glam_release!(_D_changed_18667, glam_args)
                _active_18632 = glam_release!(_active_18632, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_18659 = glam_release!(_changed_18659, glam_args)
            break
        end
        _changed_18668 = glam_release!(_changed_18668, glam_args)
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
