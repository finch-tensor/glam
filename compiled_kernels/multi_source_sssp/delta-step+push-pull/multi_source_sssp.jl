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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19884 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19885 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19885, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_c6f3a3e166394a7d9333d31e8c7b0e5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v3[v15,v14] <<Finch.initwrite(Inf)>>= ifelse(v0[v15,v14],0.0,Inf)
            end
        end
        v4 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v4[] &= (0 <= v1[v17,v16])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#19868 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19883 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19883, #delta#19854, #start#19855, D, G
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
# arguments: #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19870 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19875 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#19869, #condition#19875, #delta#19854, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ba62c10fc7744205b7a229bf565946fa(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19886_stored#19888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19886 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#19871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19886_stored#19888, #D_frontier#19856, #G_T#19886, #G_stored#19889, #bucket#19869, #condition#19874, #delta#19854, #hi#19873, #lo#19872, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_21142707b2bd4424a332cbe99f36a393(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v19,v20)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v21 = 1:v13
            for v22 = 1:v14
                if !isequal(ifelse(Finch.and((v3[v22,v21] >= v8[]),(v3[v22,v21] < v9[])),v3[v22,v21],Inf),Inf)
                    v10[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v22,v21] >= v8[]),(v3[v22,v21] < v9[])),v3[v22,v21],Inf)
                end
            end
        end
        v11 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v11[] += !isequal(v10[v24,v23],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v4,v10,v5,v6,v1,v12,v2,v9,v8,v0,v3,v7
    end
end)

# block kernel 4
# arguments: #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#19886 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#19856_stored#19887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19886_stored#19888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#19890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#19891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19892 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19886_stored#19888, #D_frontier#19856, #G_T#19886, #G_stored#19889, #bucket#19869, #delta#19854, #hi#19873, #lo#19872, #push_pull_condition#19892, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_523d9583898b4580ac8337766be0cfdf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v3,v0,v1,v5,v6,v7,v8,v9,v14,v10,v11,v4
    end
end)

# block kernel 5
# arguments: #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#19886 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19886_stored#19888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19857 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#20104 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#19886_stored#19888, #D_reached#19857, #G_T#19886, #G_stored#19889, #bucket#19869, #delta#19854, #hi#19873, #lo#19872, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_61d3604c174b48529cbb993b4ccc9430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v23 = 1:v13
            for v24 = 1:v15
                v12 .= Inf
                for v25 = 1:v14
                    v12[] <<min>>= (v0[Finch.follow(v25),v23] + v1[v25,v24])
                end
                if !isequal(v12[],Inf)
                    v11[v24,v23] <<min>>= v12[]
                end
            end
        end
        return v2,v11,v1,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 6
# arguments: #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19886_stored#19888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19886 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19857 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#19886_stored#19888, #D_reached#19857, #G_T#19886, #G_stored#19889, #bucket#19869, #delta#19854, #hi#19873, #lo#19872, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_910f2311aa404573bf047aa9a9a0922b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(v0[v23,v22],Inf)
                    for v24 = 1:v15
                        if !isequal((v0[v23,v22] + v1[v24,v23]),Inf)
                            v11[v24,v22] <<min>>= (v0[v23,v22] + v1[v24,v23])
                        end
                    end
                end
            end
        end
        return v2,v11,v3,v4,v5,v6,v7,v8,v9,v10,v1
    end
end)

# block kernel 7
# arguments: #D_reached#19857 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#19872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19886_stored#19888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19886 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#19871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19886_stored#19888, #D_frontier#19856, #G_T#19886, #G_stored#19889, #bucket#19869, #condition#19874, #delta#19854, #hi#19873, #lo#19872, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_3b4558e9df914eb2aaa35f14dedf02af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v23)
        v11 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                if !isequal(ifelse(Finch.and(Finch.and((v0[v25,v24] >= v1[]),(v0[v25,v24] < v2[])),!isequal(min(v0[v25,v24],v3[v25,v24]),v3[v25,v24])),v0[v25,v24],Inf),Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v25,v24] >= v1[]),(v0[v25,v24] < v2[])),!isequal(min(v0[v25,v24],v3[v25,v24]),v3[v25,v24])),v0[v25,v24],Inf)
                end
            end
        end
        for v26 = 1:v14
            for v27 = 1:v15
                v3[v27,v26] <<min>>= v0[v27,v26]
            end
        end
        v12 .= 0
        for v28 = 1:v22
            for v29 = 1:v23
                v12[] += !isequal(v11[v29,v28],Inf)
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v11,v5,v6,v7,v13,v8,v2,v1,v9,v3,v10
    end
end)

# block kernel 8
# arguments: #bucket#19869 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19886_stored#19888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19886 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#19870 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19875 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19886_stored#19888, #G_T#19886, #G_stored#19889, #bucket#19869, #condition#19875, #delta#19854, #start#19855, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_ef44ba23bf9c4de2bae0d24953ae5138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v0[] += 1
        v8 .= 0
        for v16 = 1:v10
            for v17 = 1:v11
                v8[] += Finch.and((v1[v17,v16] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v17,v16],Inf))
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 9
# arguments: #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19876 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19877 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#19865, #G_L#19862, #bucket#19876, #condition#19882, #delta#19854, #start#19855, D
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

# block kernel 10
# arguments: #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19876 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#19865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#19878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#19856, #G_H#19865, #G_L#19862, #bucket#19876, #condition#19881, #delta#19854, #hi#19880, #lo#19879, #start#19855, D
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

# block kernel 11
# arguments: #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#19865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19876 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#19857 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#19878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#19856, #G_H#19865, #G_L#19862, #bucket#19876, #condition#19881, #delta#19854, #hi#19880, #lo#19879, #start#19855, D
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
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_be4128de33fa4aa8bc8561882c786257(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v20,v21)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(v0[v23,v22],Inf)
                    for v24 = 1:v15
                        if !isequal((v0[v23,v22] + v1[v24,v23]),Inf)
                            v9[v24,v22] <<min>>= (v0[v23,v22] + v1[v24,v23])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v25 = 1:v20
            for v26 = 1:v21
                if !isequal(ifelse(Finch.and(Finch.and((v9[v26,v25] >= v2[]),(v9[v26,v25] < v3[])),!isequal(min(v9[v26,v25],v4[v26,v25]),v4[v26,v25])),v9[v26,v25],Inf),Inf)
                    v0[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v9[v26,v25] >= v2[]),(v9[v26,v25] < v3[])),!isequal(min(v9[v26,v25],v4[v26,v25]),v4[v26,v25])),v9[v26,v25],Inf)
                end
            end
        end
        for v27 = 1:v20
            for v28 = 1:v21
                v4[v28,v27] <<min>>= v9[v28,v27]
            end
        end
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += !isequal(v0[v30,v29],Inf)
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v1,v6,v11,v7,v3,v2,v8,v4
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19876 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19855 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#19862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#19856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19857 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#19877 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#19865, #G_L#19862, #bucket#19876, #condition#19882, #delta#19854, #start#19855, D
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
    Finch.@finch_kernel function kernel_311117e4b6fe4d9baeb4159ba7c6b138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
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
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 13
# arguments: ##G_T#19893_stored#19894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19893_stored#19894, #G_T#19893, #G_stored#19895, #changed#19899, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_98873824d8d5442a8ce200b3cefb394c(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#19893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19893_stored#19894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19900 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#19904 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#19896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#19897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19898 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19893_stored#19894, #D_new_prev#19904, #D_prev#19900, #G_T#19893, #G_stored#19895, #push_pull_condition#19898, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_98b9887771c44f8ab113a649a156b5e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v6 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                v6[v24,v23] <<Finch.initwrite(Inf)>>= v0[v24,v23]
            end
        end
        v7 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                v7[v26,v25] <<Finch.initwrite(Inf)>>= v1[v26,v25]
            end
        end
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v2,0),1)) * max(min(finch_size(v0,1),v3[]),1))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v4,0)),1)) * max(v5[],1))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v8[] <= v9[])
        return v3,v7,v6,v2,v5,v10,v0,v4
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#19893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19893_stored#19894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#19904 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19900 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#20405 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#19893_stored#19894, #D_new_prev#19904, #D_prev#19900, #G_T#19893, #G_stored#19895, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.ShortCircuitScalar{Inf, Float64}()
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_da7e4564924e47adafa4cfb8a5627e75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= Inf
        for v21 = 1:v9
            for v22 = 1:v11
                v8 .= Inf
                for v23 = 1:v10
                    v8[] <<min>>= (v0[v23,v21] + v1[v23,v22])
                end
                v7[v22,v21] <<min>>= v8[]
            end
        end
        return v2,v3,v4,v1,v5,v0,v7,v6
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19893_stored#19894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#19904 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19900 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#19893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#19893_stored#19894, #D_new_prev#19904, #D_prev#19900, #G_T#19893, #G_stored#19895, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_218ccbc47d6046ddb4fd0025c6f47733(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        v7 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                if !isequal(v0[v21,v20],Inf)
                    for v22 = 1:v11
                        v7[v22,v20] <<min>>= (v0[v21,v20] + v1[v22,v21])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v1
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19900 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#19904 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19893_stored#19894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_changed#19903 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#19907 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#19899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19893_stored#19894, #G_T#19893, #G_stored#19895, #changed#19899, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_7fb246843d5e4885bd420dc402b00234(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v13
            for v24 = 1:v14
                v0[v24,v23] <<min>>= v1[v24,v23]
            end
        end
        v8 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                v8[] |= !isequal(v0[v26,v25],v2[v26,v25])
            end
        end
        v9 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                v9[] |= !isequal(v1[v28,v27],v3[v28,v27])
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v6,v10,v0,v1,v7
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
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_19884, _condition_19885, D_new, _delta_19854, _start_19855, _ok_19868, _condition_19883, _bucket_19869, _remaining_19870, _condition_19875, _G_T_19886, _G_stored_19889, __G_T_19886_stored_19888, _lo_19872, _hi_19873, _D_frontier_19856, _count_19871, _condition_19874, __D_frontier_19856_stored_19887, _push_pull_cost_19890, _push_pull_cost_19891, _push_pull_condition_19892, _D_reached_19857, _short_circuit_20104, _G_L_19862, _G_H_19865, _bucket_19876, _remaining_19877, _condition_19882, _lo_19879, _hi_19880, _count_19878, _condition_19881, _G_T_19893, _G_stored_19895, __G_T_19893_stored_19894, _changed_19899, _D_prev_19900, _D_new_prev_19904, _push_pull_cost_19896, _push_pull_cost_19897, _push_pull_condition_19898, _short_circuit_20405, _D_changed_19903, _D_new_changed_19907
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_19885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_19885, D, D_new, G, ) = kernel_c6f3a3e166394a7d9333d31e8c7b0e5e(S, G, D_new, D, _ok_19884, _condition_19885, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19884 = glam_release!(_ok_19884, glam_args)
    if _condition_19885[]
        _condition_19885 = glam_release!(_condition_19885, glam_args)
        _delta_19854 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_19855 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_19868 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_19883 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_19883, _delta_19854, _start_19855, D, G, ) = kernel_85b685dec94c4dfcbdda7c45411d4114(D, G, _delta_19854, _start_19855, _ok_19868, _condition_19883, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_19868 = glam_release!(_ok_19868, glam_args)
        if _condition_19883[]
            _condition_19883 = glam_release!(_condition_19883, glam_args)
            _bucket_19869 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19870 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19875 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_19869, _condition_19875, _delta_19854, _start_19855, D, G, ) = kernel_ba62c10fc7744205b7a229bf565946fa(_delta_19854, _start_19855, D, G, _bucket_19869, _remaining_19870, _condition_19875)
            _remaining_19870 = glam_release!(_remaining_19870, glam_args)
            _G_T_19886 = glam_transpose(G, (1, 0,))
            _G_stored_19889 = glam_dimension_size(G, 1)
            __G_T_19886_stored_19888 = glam_dimension_size(_G_T_19886, 1)
            while _condition_19875[]
                _condition_19875 = glam_release!(_condition_19875, glam_args)
                _lo_19872 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19873 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_19856 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _count_19871 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_19886_stored_19888, _D_frontier_19856, _G_T_19886, _G_stored_19889, _bucket_19869, _condition_19874, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, G, ) = kernel_21142707b2bd4424a332cbe99f36a393(_start_19855, _bucket_19869, _delta_19854, D, __G_T_19886_stored_19888, _G_T_19886, _G_stored_19889, G, _lo_19872, _hi_19873, _D_frontier_19856, _count_19871, _condition_19874, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1))
                _count_19871 = glam_release!(_count_19871, glam_args)
                while _condition_19874[]
                    _condition_19874 = glam_release!(_condition_19874, glam_args)
                    __D_frontier_19856_stored_19887 = glam_dimension_size(_D_frontier_19856, 1)
                    _push_pull_cost_19890 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_19891 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_19892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_19886_stored_19888, _D_frontier_19856, _G_T_19886, _G_stored_19889, _bucket_19869, _delta_19854, _hi_19873, _lo_19872, _push_pull_condition_19892, _start_19855, D, G, ) = kernel_523d9583898b4580ac8337766be0cfdf(_D_frontier_19856, _G_T_19886, __D_frontier_19856_stored_19887, __G_T_19886_stored_19888, G, _G_stored_19889, _bucket_19869, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, _push_pull_cost_19890, _push_pull_cost_19891, _push_pull_condition_19892)
                    __D_frontier_19856_stored_19887 = glam_release!(__D_frontier_19856_stored_19887, glam_args)
                    _push_pull_cost_19890 = glam_release!(_push_pull_cost_19890, glam_args)
                    _push_pull_cost_19891 = glam_release!(_push_pull_cost_19891, glam_args)
                    if _push_pull_condition_19892[]
                        _push_pull_condition_19892 = glam_release!(_push_pull_condition_19892, glam_args)
                        _D_reached_19857 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_19856, 0), finch_size(_G_T_19886, 0), ))
                        _short_circuit_20104 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_19886_stored_19888, _D_reached_19857, _G_T_19886, _G_stored_19889, _bucket_19869, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, G, ) = kernel_61d3604c174b48529cbb993b4ccc9430(_D_frontier_19856, _G_T_19886, __G_T_19886_stored_19888, _G_stored_19889, _bucket_19869, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, G, _D_reached_19857, _short_circuit_20104, finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1), finch_size(_G_T_19886, 0))
                        _D_frontier_19856 = glam_release!(_D_frontier_19856, glam_args)
                        _short_circuit_20104 = glam_release!(_short_circuit_20104, glam_args)
                    else
                        _push_pull_condition_19892 = glam_release!(_push_pull_condition_19892, glam_args)
                        _D_reached_19857 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_19856, 0), finch_size(G, 1), ))
                        (__G_T_19886_stored_19888, _D_reached_19857, _G_T_19886, _G_stored_19889, _bucket_19869, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, G, ) = kernel_910f2311aa404573bf047aa9a9a0922b(_D_frontier_19856, G, __G_T_19886_stored_19888, _G_T_19886, _G_stored_19889, _bucket_19869, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, _D_reached_19857, finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1), finch_size(G, 1))
                        _D_frontier_19856 = glam_release!(_D_frontier_19856, glam_args)
                    end
                    _D_frontier_19856 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_reached_19857, 0), finch_size(_D_reached_19857, 1), ))
                    _count_19871 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_19874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_19886_stored_19888, _D_frontier_19856, _G_T_19886, _G_stored_19889, _bucket_19869, _condition_19874, _delta_19854, _hi_19873, _lo_19872, _start_19855, D, G, ) = kernel_3b4558e9df914eb2aaa35f14dedf02af(_D_reached_19857, _lo_19872, _hi_19873, D, __G_T_19886_stored_19888, _G_T_19886, _G_stored_19889, _bucket_19869, _delta_19854, _start_19855, G, _D_frontier_19856, _count_19871, _condition_19874, finch_size(_D_reached_19857, 0), finch_size(_D_reached_19857, 1), finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1))
                    _D_reached_19857 = glam_release!(_D_reached_19857, glam_args)
                    _count_19871 = glam_release!(_count_19871, glam_args)
                end
                _condition_19874 = glam_release!(_condition_19874, glam_args)
                _remaining_19870 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19875 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_19886_stored_19888, _G_T_19886, _G_stored_19889, _bucket_19869, _condition_19875, _delta_19854, _start_19855, D, G, ) = kernel_ef44ba23bf9c4de2bae0d24953ae5138(_bucket_19869, D, _start_19855, _delta_19854, __G_T_19886_stored_19888, _G_T_19886, _G_stored_19889, G, _remaining_19870, _condition_19875, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_19856 = glam_release!(_D_frontier_19856, glam_args)
                _hi_19873 = glam_release!(_hi_19873, glam_args)
                _lo_19872 = glam_release!(_lo_19872, glam_args)
                _remaining_19870 = glam_release!(_remaining_19870, glam_args)
            end
            _condition_19875 = glam_release!(_condition_19875, glam_args)
            __G_T_19886_stored_19888 = glam_release!(__G_T_19886_stored_19888, glam_args)
            _G_T_19886 = glam_release!(_G_T_19886, glam_args)
            _G_stored_19889 = glam_release!(_G_stored_19889, glam_args)
            _bucket_19869 = glam_release!(_bucket_19869, glam_args)
            _delta_19854 = glam_release!(_delta_19854, glam_args)
            _start_19855 = glam_release!(_start_19855, glam_args)
        else
            _condition_19883 = glam_release!(_condition_19883, glam_args)
            _G_L_19862 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_19865 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_19876 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19877 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19882 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_19865, _G_L_19862, _bucket_19876, _condition_19882, _delta_19854, _start_19855, D, ) = kernel_b6e20bf338ff47909b649eff2c5574e4(_delta_19854, G, _start_19855, D, _G_L_19862, _G_H_19865, _bucket_19876, _remaining_19877, _condition_19882, finch_size(G, 0), finch_size(G, 1))
            _remaining_19877 = glam_release!(_remaining_19877, glam_args)
            while _condition_19882[]
                _condition_19882 = glam_release!(_condition_19882, glam_args)
                _lo_19879 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19880 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_19856 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _count_19878 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19881 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_19856, _G_H_19865, _G_L_19862, _bucket_19876, _condition_19881, _delta_19854, _hi_19880, _lo_19879, _start_19855, D, ) = kernel_3fda83dbf7ae43809a0e986e8aba5d60(_start_19855, _bucket_19876, _delta_19854, D, _G_H_19865, _G_L_19862, _lo_19879, _hi_19880, _D_frontier_19856, _count_19878, _condition_19881, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1))
                _count_19878 = glam_release!(_count_19878, glam_args)
                while _condition_19881[]
                    _condition_19881 = glam_release!(_condition_19881, glam_args)
                    _D_reached_19857 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1), ))
                    _count_19878 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_19881 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_19856, _G_H_19865, _G_L_19862, _bucket_19876, _condition_19881, _delta_19854, _hi_19880, _lo_19879, _start_19855, D, ) = kernel_be4128de33fa4aa8bc8561882c786257(_D_frontier_19856, _G_L_19862, _lo_19879, _hi_19880, D, _G_H_19865, _bucket_19876, _delta_19854, _start_19855, _D_reached_19857, _count_19878, _condition_19881, finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1), finch_size(_G_L_19862, 1), finch_size(_D_reached_19857, 0), finch_size(_D_reached_19857, 1))
                    _D_reached_19857 = glam_release!(_D_reached_19857, glam_args)
                    _count_19878 = glam_release!(_count_19878, glam_args)
                end
                _condition_19881 = glam_release!(_condition_19881, glam_args)
                _D_frontier_19856 = glam_release!(_D_frontier_19856, glam_args)
                _D_frontier_19856 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_19857 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_19877 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19882 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_19865, _G_L_19862, _bucket_19876, _condition_19882, _delta_19854, _start_19855, D, ) = kernel_311117e4b6fe4d9baeb4159ba7c6b138(D, _lo_19879, _hi_19880, _G_H_19865, _bucket_19876, _start_19855, _delta_19854, _G_L_19862, _D_frontier_19856, _D_reached_19857, _remaining_19877, _condition_19882, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_19865, 1), finch_size(_D_frontier_19856, 0), finch_size(_D_frontier_19856, 1), finch_size(_D_reached_19857, 0), finch_size(_D_reached_19857, 1))
                _D_frontier_19856 = glam_release!(_D_frontier_19856, glam_args)
                _D_reached_19857 = glam_release!(_D_reached_19857, glam_args)
                _hi_19880 = glam_release!(_hi_19880, glam_args)
                _lo_19879 = glam_release!(_lo_19879, glam_args)
                _remaining_19877 = glam_release!(_remaining_19877, glam_args)
            end
            _condition_19882 = glam_release!(_condition_19882, glam_args)
            _G_H_19865 = glam_release!(_G_H_19865, glam_args)
            _G_L_19862 = glam_release!(_G_L_19862, glam_args)
            _bucket_19876 = glam_release!(_bucket_19876, glam_args)
            _delta_19854 = glam_release!(_delta_19854, glam_args)
            _start_19855 = glam_release!(_start_19855, glam_args)
        end
    else
        _condition_19885 = glam_release!(_condition_19885, glam_args)
        _G_T_19893 = glam_transpose(G, (1, 0,))
        _G_stored_19895 = glam_dimension_size(G, 1)
        __G_T_19893_stored_19894 = glam_dimension_size(_G_T_19893, 1)
        _changed_19899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_19893_stored_19894, _G_T_19893, _G_stored_19895, _changed_19899, D, D_new, G, ) = kernel_98873824d8d5442a8ce200b3cefb394c(__G_T_19893_stored_19894, _G_T_19893, _G_stored_19895, D, D_new, G, _changed_19899)
        while _changed_19899[]
            _changed_19899 = glam_release!(_changed_19899, glam_args)
            _D_prev_19900 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _D_new_prev_19904 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
            _push_pull_cost_19896 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_19897 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_19898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_19893_stored_19894, _D_new_prev_19904, _D_prev_19900, _G_T_19893, _G_stored_19895, _push_pull_condition_19898, D, G, ) = kernel_98b9887771c44f8ab113a649a156b5e5(D, D_new, _G_T_19893, __G_T_19893_stored_19894, G, _G_stored_19895, _D_prev_19900, _D_new_prev_19904, _push_pull_cost_19896, _push_pull_cost_19897, _push_pull_condition_19898, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _push_pull_cost_19896 = glam_release!(_push_pull_cost_19896, glam_args)
            _push_pull_cost_19897 = glam_release!(_push_pull_cost_19897, glam_args)
            if _push_pull_condition_19898[]
                _push_pull_condition_19898 = glam_release!(_push_pull_condition_19898, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(_G_T_19893, 0), ))
                _short_circuit_20405 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_19893_stored_19894, _D_new_prev_19904, _D_prev_19900, _G_T_19893, _G_stored_19895, D, D_new, G, ) = kernel_da7e4564924e47adafa4cfb8a5627e75(D, _G_T_19893, __G_T_19893_stored_19894, _D_new_prev_19904, _D_prev_19900, _G_stored_19895, G, D_new, _short_circuit_20405, finch_size(D, 0), finch_size(D, 1), finch_size(_G_T_19893, 0))
                _short_circuit_20405 = glam_release!(_short_circuit_20405, glam_args)
            else
                _push_pull_condition_19898 = glam_release!(_push_pull_condition_19898, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(G, 1), ))
                (__G_T_19893_stored_19894, _D_new_prev_19904, _D_prev_19900, _G_T_19893, _G_stored_19895, D, D_new, G, ) = kernel_218ccbc47d6046ddb4fd0025c6f47733(D, G, __G_T_19893_stored_19894, _D_new_prev_19904, _D_prev_19900, _G_T_19893, _G_stored_19895, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1))
            end
            _D_changed_19903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _D_new_changed_19907 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_19899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_19893_stored_19894, _G_T_19893, _G_stored_19895, _changed_19899, D, D_new, G, ) = kernel_7fb246843d5e4885bd420dc402b00234(D, D_new, _D_prev_19900, _D_new_prev_19904, __G_T_19893_stored_19894, _G_T_19893, _G_stored_19895, G, _D_changed_19903, _D_new_changed_19907, _changed_19899, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_changed_19903 = glam_release!(_D_changed_19903, glam_args)
            _D_new_changed_19907 = glam_release!(_D_new_changed_19907, glam_args)
            _D_new_prev_19904 = glam_release!(_D_new_prev_19904, glam_args)
            _D_prev_19900 = glam_release!(_D_prev_19900, glam_args)
        end
        _changed_19899 = glam_release!(_changed_19899, glam_args)
        __G_T_19893_stored_19894 = glam_release!(__G_T_19893_stored_19894, glam_args)
        _G_T_19893 = glam_release!(_G_T_19893, glam_args)
        _G_stored_19895 = glam_release!(_G_stored_19895, glam_args)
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
