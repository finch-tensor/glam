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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#11720 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#11720, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c605fab1e333455c9bd5cc36335fa2eb(v0,v1,v2)
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#11756 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#11757 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#11757, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_dfb306e6b8ea4cff970aa2ea3ecf4ceb(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#11726 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#11722, #init_arg#11726, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_d2191afc13194f3dbab27626d49a4e5d(v0,v1,v2,v3,v4,v5)
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#11734 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#11755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11724, #condition#11755, #delta#11722, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_6129995e891f4d5489d3c568756b06d7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v11 = 1:v7
            for v12 = 1:v8
                v5[] &= Finch.or(isequal(v0[v12,v11],Inf),!((v1[] <= v0[v12,v11])))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 4
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#11736 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11743 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11764 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#11735, #condition#11743, #delta#11722, #init_arg#11764, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_693fa135b35b4add86d602b7fdb2a435(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5[] <<Finch.initwrite(0)>>= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v7,v1,v8,v2,v3,v4
    end
end)

# block kernel 5
# arguments: #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11737 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11724, #active#11758, #bucket#11735, #condition#11742, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_4b8a892bb1e34233a46ecc2d29dd9f6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v11
            v8[v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v16] >= v6[]),(v3[v16] < v7[])),v3[v16],Inf)
        end
        v9 .= 0
        for v17 = 1:v15
            v9[] += !isequal(v8[v17],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 6
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11740 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11737 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11742 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11770 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #condition#11742, #delta#11722, #hi#11739, #init_arg#11770, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_81b7696a74d848189733975f348627c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v16
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v17
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v14
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v0,v9,v5,v6,v12,v7,v4,v13,v3,v8,v2,v1
    end
end)

# block kernel 7
# arguments: ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11742 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_in_dense#11771, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #condition#11742, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_af118a1bdea6495186e99e859d695866(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11740 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11737 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_in_dense#11771, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #condition#11742, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_36e8e3b1b6f24597a2a333f721349d64(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v21,v22)
        v11 .= Inf
        for v23 = 1:v15
            v11[v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v23],v1[v23]),v1[v23],Inf)
        end
        for v24 = 1:v21
            if !isequal(v11[v24],Inf)
                v0[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v21
            if !isequal(v11[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v11[v25] + v2[v26,v25]),Inf)
                        v12[v26] <<min>>= (v11[v25] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v22
            v3[v27] <<min>>= v12[v27]
        end
        v1 .= Inf
        for v28 = 1:v19
            v1[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v28] >= v4[]),(v3[v28] < v5[])),v3[v28],Inf)
        end
        v13 .= 0
        for v29 = 1:v16
            v13[] += !isequal(v1[v29],v0[v29])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 9
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11758_nnz#11774 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11758_use_dense#11772 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11758_to_sparse#11773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_to_sparse#11773, ##active#11758_use_dense#11772, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_021cce93ace04c6e820a7c568d28ac1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        v10 .= Inf
        for v21 = 1:v14
            v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
        end
        v11 .= 0
        for v22 = 1:v20
            v11[] += !isequal(v10[v22],Inf)
        end
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11758_use_dense#11772 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11758_alt#11769, ##active#11758_use_dense#11772, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_0d3742a49dba445999c687f0c2bda3c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11758_alt#11769, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_d2366755d09843f1a22aa67eda4e23bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v18 = 1:v11
            if !isequal(ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf),Inf)
                v10[v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf)
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 12
# arguments: ##active#11758_stored#11775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_use_dense#11772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_use_dense#11772, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7199c66b875c42389be21811a299f8ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11758_use_dense#11772 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11758_alt#11769, ##active#11758_use_dense#11772, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_504b75e46fbe4a2bb4a552a80afca11d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: ##active#11758_use_dense#11772 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_in_dense#11771, ##active#11758_use_dense#11772, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e8433cc7047c40f9a3256d37ae374840(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11740 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11758_alt#11769, ##active#11758_in_dense#11771, #D_bucket_prev#11725, #D_reached#11740, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ae4b794c78af4c4c82f39a8d6d2d447c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11740 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11758_alt#11769, ##active#11758_in_dense#11771, #D_bucket_prev#11725, #D_reached#11740, #active#11758, #bucket#11735, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9d8d8378a9864b6aa14dcc4d9cee4b15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11740 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#11738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11737 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_in_dense#11771, #D_bucket#11724, #D_bucket_prev#11725, #active#11758, #bucket#11735, #condition#11742, #delta#11722, #hi#11739, #lo#11738, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_3ec554c0795a4dd6b3ad93db9e2049c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        for v23 = 1:v16
            v0[v23] <<min>>= v1[v23]
        end
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v2[]),(v0[v24] < v3[])),v0[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v22
            v13[] += !isequal(v12[v25],v4[v25])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 18
# arguments: ##active#11758_in_dense#11771 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11758_in_alt#11776 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11758_alt#11769, ##active#11758_in_alt#11776, #active#11758, #bucket#11735, #delta#11722, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9018f759794a4393bb6bc83c458a3fe5(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 19
# arguments: ##active#11758_alt#11769 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #active#11758, #bucket#11735, #delta#11722, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_563915e5729948539eb86ee09fa45db0(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v12 = 1:v7
            v6[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 20
# arguments: #bucket#11735 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11758 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#11736 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#11758, #bucket#11735, #condition#11743, #delta#11722, #start#11723, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_2732579ce3c948d18d23d6a297967cbd(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v6 .= 0
        for v12 = 1:v8
            v6[] += Finch.and((v1[v12] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v12],Inf))
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 21
# arguments: #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#11745 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#11731, #G_L#11728, #bucket#11744, #condition#11754, #delta#11722, #start#11723, D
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
    Finch.@finch_kernel function kernel_ba23b6df71e84985b82efbee2e378dea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] <<Finch.initwrite(0)>>= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 22
# arguments: #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11724, #G_H#11731, #G_L#11728, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_15a387fca799499b976eb52ab073b47a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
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

# block kernel 23
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11766 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #bucket#11744, #delta#11722, #hi#11748, #init_arg#11766, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_f57a297189e343caa5993b04304a9797(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v0,v9,v1,v2,v3,v4,v5,v10,v6,v7,v8
    end
end)

# block kernel 24
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11778 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #init_arg#11778, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v17 = 1
        v18 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_43cf1479ff6c431498660aae79801ea3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
        v11 .= Inf
        for v24 = 1:v15
            if !isequal(v0[v24],Inf)
                for v25 = 1:v17
                    if !isequal((v0[v24] + v1[v25,v24]),Inf)
                        v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                    end
                end
            end
        end
        for v26 = 1:v23
            v2[v26] <<min>>= v11[v26]
        end
        v0 .= Inf
        for v27 = 1:v18
            v0[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v27] >= v3[]),(v2[v27] < v4[])),v2[v27],Inf)
        end
        v12 .= 0
        for v28 = 1:v15
            v12[] += !isequal(v0[v28],v5[v28])
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v3,v10,v2
    end
end)

# block kernel 25
# arguments: ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_alt#11777, ##active#11759_in_dense#11779, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_673b23d5d6b344a0b3b18ff28d18b5a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_alt#11777, ##active#11759_in_dense#11779, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_7d809cdf6bea44d7b3a5c2ce8a6535d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
        v12 .= Inf
        for v26 = 1:v16
            v12[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
        end
        for v27 = 1:v24
            if !isequal(v12[v27],Inf)
                v0[v27] := v1[v27]
            end
        end
        v13 .= Inf
        for v28 = 1:v24
            if !isequal(v12[v28],Inf)
                for v29 = 1:v19
                    if !isequal((v12[v28] + v2[v29,v28]),Inf)
                        v13[v29] <<min>>= (v12[v28] + v2[v29,v28])
                    end
                end
            end
        end
        for v30 = 1:v25
            v3[v30] <<min>>= v13[v30]
        end
        v1 .= Inf
        for v31 = 1:v20
            v1[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v31] >= v4[]),(v3[v31] < v5[])),v3[v31],Inf)
        end
        v14 .= 0
        for v32 = 1:v17
            v14[] += !isequal(v1[v32],v0[v32])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v6,v7,v1,v0,v8,v2,v12,v9,v15,v10,v5,v4,v11,v3
    end
end)

# block kernel 27
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_nnz#11782 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11759_use_dense#11780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11759_to_sparse#11781 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_alt#11777, ##active#11759_to_sparse#11781, ##active#11759_use_dense#11780, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8ea3d0a8bbe54833b47818dbe272e12e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v11 .= Inf
        for v24 = 1:v15
            v11[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v12 .= 0
        for v25 = 1:v23
            v12[] += !isequal(v11[v25],Inf)
        end
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * finch_size(v11,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 28
# arguments: #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11780 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11759_alt#11777, ##active#11759_use_dense#11780, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_7a46d3b29d374f17b676ddda094a5263(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 29
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11759_alt#11777, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_3198781c826d4b5286227d3496f82172(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 30
# arguments: ##active#11759_stored#11783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11780 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_alt#11777, ##active#11759_use_dense#11780, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f4142a636708431fb33c32a7c5219575(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11780 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11759_alt#11777, ##active#11759_use_dense#11780, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_44772244bb744b76afe6c3aaa92afd48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 32
# arguments: ##active#11759_use_dense#11780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_alt#11777, ##active#11759_in_dense#11779, ##active#11759_use_dense#11780, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e823b7639fa42439226400cd653dbc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 33
# arguments: #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11759_alt#11777, ##active#11759_in_dense#11779, #D_bucket_prev#11725, #D_reached#11749, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_5c0c25ed72364e83a19126536f43203f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v2,v13,v6,v3,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 34
# arguments: ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#11759_alt#11777, ##active#11759_in_dense#11779, #D_bucket_prev#11725, #D_reached#11749, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_61f6cf516ff04b0fb42bd86181764c02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v0,v4,v2,v13,v5,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_alt#11777, ##active#11759_in_dense#11779, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_36c0276d7d494ff5bdbe8a40f2d110f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
        for v26 = 1:v17
            v0[v26] <<min>>= v1[v26]
        end
        v13 .= Inf
        for v27 = 1:v16
            v13[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v27] >= v2[]),(v0[v27] < v3[])),v0[v27],Inf)
        end
        v14 .= 0
        for v28 = 1:v25
            v14[] += !isequal(v13[v28],v4[v28])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v5,v6,v13,v4,v7,v8,v9,v10,v15,v11,v3,v2,v12,v0
    end
end)

# block kernel 36
# arguments: ##active#11759_in_dense#11779 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_alt#11784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11759_in_alt#11784, #G_H#11731, #G_L#11728, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d2cc56904bdd4c82b7b5554cec144c7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11767 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#11724_prev#11760, #D_bucket#11724, #G_H#11731, #G_L#11728, #bucket#11744, #delta#11722, #init_arg#11767, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_cab4fac1b8f04993944e7ba328e3190e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v8 .= Inf
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v18] >= v1[]),(v0[v18] < v2[])),v0[v18],Inf)
        end
        v9 .= Inf
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(Inf)>>= v8[v19]
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v9,v8,v3,v4,v5,v6,v10,v7,v0
    end
end)

# block kernel 38
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#11751 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#11745 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11754 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11765 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#11724_prev#11760, #G_H#11731, #G_L#11728, #active#11761, #bucket#11744, #condition#11754, #delta#11722, #init_arg#11765, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v15 = 1
        v16 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_6fe46f0be05346adac9c3727056c8f3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
        v9 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v15
                    if !isequal((v0[v22] + v1[v23,v22]),Inf)
                        v9[v23] <<min>>= (v0[v22] + v1[v23,v22])
                    end
                end
            end
        end
        for v24 = 1:v21
            v2[v24] <<min>>= v9[v24]
        end
        v3[] += 1
        v10 .= 0
        for v25 = 1:v16
            v10[] += Finch.and((v2[v25] >= (v4[] + (v3[] * v5[]))),!isequal(v2[v25],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v6,v1,v7,v8,v3,v11,v5,v12,v4,v2
    end
end)

# block kernel 39
# arguments: #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11754 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11794 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#11724_prev#11760, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11754, #delta#11722, #init_arg#11794, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_595ec29da8174470b80339bd37f30eb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 40
# arguments: ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11754 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11754, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c4d979bcd12d4a48ab96de0ffbdbe881(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 41
# arguments: #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_32fbe3f3b68740c882a32a21542992e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v24] >= v10[]),(v3[v24] < v11[])),v3[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v23
            v13[] += !isequal(v12[v25],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 42
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11786 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #init_arg#11786, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
        v20 = 1
        v21 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_02bf2c769a1945c2abd2ede99268bc30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
        v14 .= Inf
        for v29 = 1:v27
            if !isequal(v13[v29],Inf)
                for v30 = 1:v20
                    if !isequal((v13[v29] + v1[v30,v29]),Inf)
                        v14[v30] <<min>>= (v13[v29] + v1[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v28
            v2[v31] <<min>>= v14[v31]
        end
        v0 .= Inf
        for v32 = 1:v21
            v0[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v32] >= v3[]),(v2[v32] < v4[])),v2[v32],Inf)
        end
        v15 .= 0
        for v33 = 1:v18
            v15[] += !isequal(v0[v33],v13[v33])
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v3,v12,v2
    end
end)

# block kernel 43
# arguments: ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_befbf197f4834e9d90597e7a97ef5b09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_3d407a855b7f43f9812fc7e3ba48abe3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        for v32 = 1:v29
            if !isequal(v15[v32],Inf)
                v0[v32] := v1[v32]
            end
        end
        v16 .= Inf
        for v33 = 1:v29
            if !isequal(v15[v33],Inf)
                for v34 = 1:v22
                    if !isequal((v15[v33] + v2[v34,v33]),Inf)
                        v16[v34] <<min>>= (v15[v33] + v2[v34,v33])
                    end
                end
            end
        end
        for v35 = 1:v30
            v3[v35] <<min>>= v16[v35]
        end
        v1 .= Inf
        for v36 = 1:v23
            v1[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v36] >= v4[]),(v3[v36] < v5[])),v3[v36],Inf)
        end
        v17 .= 0
        for v37 = 1:v20
            v17[] += !isequal(v1[v37],v0[v37])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v15,v12,v18,v13,v5,v4,v14,v3
    end
end)

# block kernel 45
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_nnz#11790 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11759_to_sparse#11789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_to_sparse#11789, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c71d77ab0dc642d69aed285fd7e19ab5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
        v14 .= Inf
        for v29 = 1:v18
            v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v15 .= 0
        for v30 = 1:v28
            v15[] += !isequal(v14[v30],Inf)
        end
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 46
# arguments: #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_bbe8cc8f0d034897b08cd97c55607c6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            if !isequal(v0[v27],Inf)
                v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_8e1dda45307644acabe57bfcf73cc41c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v26 = 1:v15
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf),Inf)
                v14[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 48
# arguments: ##active#11759_stored#11791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_69536e9ba36c4ac8ad315c4873569b40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_864a6e4a55c147dfb4afef7dac615d32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 50
# arguments: ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_66d9dee21b394f3da32c407668913440(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket_prev#11725, #D_reached#11749, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_8d4dd2abd3434be5a644bb72e630fcda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v2[v29] := v1[v29]
            end
        end
        v16 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                for v31 = 1:v21
                    if !isequal((v0[v30] + v3[v31,v30]),Inf)
                        v16[v31] <<min>>= (v0[v30] + v3[v31,v30])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v16,v9,v3,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket_prev#11725, #D_reached#11749, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_cd59bb7905b9434292addfa2c1d7f935(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v2[v29] := v1[v29]
            end
        end
        v16 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                for v31 = 1:v21
                    if !isequal((v0[v30] + v3[v31,v30]),Inf)
                        v16[v31] <<min>>= (v0[v30] + v3[v31,v30])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v16,v8,v3,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_697e256f71194932a1e64bc864f27e21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
        for v31 = 1:v20
            v0[v31] <<min>>= v1[v31]
        end
        v16 .= Inf
        for v32 = 1:v19
            v16[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32] >= v2[]),(v0[v32] < v3[])),v0[v32],Inf)
        end
        v17 .= 0
        for v33 = 1:v30
            v17[] += !isequal(v16[v33],v4[v33])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v9,v16,v4,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 54
# arguments: ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_alt#11792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_alt#11792, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d91f4d7aaab04969bcda273716a383da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 55
# arguments: ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_d5ed6e4c5f344eae9ba8a363defeb65c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 56
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#11751 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#11745 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11754, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_e54d791444ec435b8c24ec7f502b6ff2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
        v12 .= Inf
        for v28 = 1:v17
            v12[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v28] >= v1[]),(v0[v28] < v2[])),v0[v28],Inf)
        end
        v13 .= Inf
        for v29 = 1:v18
            v13[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v29],v12[v29]),v12[v29],Inf)
        end
        for v30 = 1:v26
            if !isequal(v13[v30],Inf)
                v3[v30] := v12[v30]
            end
        end
        v14 .= Inf
        for v31 = 1:v26
            if !isequal(v13[v31],Inf)
                for v32 = 1:v20
                    if !isequal((v13[v31] + v4[v32,v31]),Inf)
                        v14[v32] <<min>>= (v13[v31] + v4[v32,v31])
                    end
                end
            end
        end
        for v33 = 1:v27
            v0[v33] <<min>>= v14[v33]
        end
        v5[] += 1
        v15 .= 0
        for v34 = 1:v17
            v15[] += Finch.and((v0[v34] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v34],Inf))
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v3,v8,v9,v4,v10,v11,v13,v5,v16,v7,v6,v0
    end
end)

# block kernel 57
# arguments: #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_dca08ee2d51c4ca4b759c77e8eff1980(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        for v26 = 1:v16
            v13[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v26] >= v11[]),(v3[v26] < v12[])),v3[v26],Inf)
        end
        v14 .= 0
        for v27 = 1:v25
            v14[] += !isequal(v13[v27],Inf)
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v6,v13,v7,v8,v9,v10,v1,v15,v2,v12,v11,v0,v3
    end
end)

# block kernel 58
# arguments: #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11786 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #init_arg#11786, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
        v21 = 1
        v22 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_5a950ef395ac463f90d730e2a8e7111d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
        v15 .= Inf
        for v31 = 1:v29
            if !isequal(v14[v31],Inf)
                for v32 = 1:v21
                    if !isequal((v14[v31] + v1[v32,v31]),Inf)
                        v15[v32] <<min>>= (v14[v31] + v1[v32,v31])
                    end
                end
            end
        end
        for v33 = 1:v30
            v2[v33] <<min>>= v15[v33]
        end
        v0 .= Inf
        for v34 = 1:v22
            v0[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v34] >= v3[]),(v2[v34] < v4[])),v2[v34],Inf)
        end
        v16 .= 0
        for v35 = 1:v19
            v16[] += !isequal(v0[v35],v14[v35])
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v3,v13,v2
    end
end)

# block kernel 59
# arguments: ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_54fadd4eab494012bbd476596cad4a5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 60
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v23 = 1
        v24 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_d787ed4a9c8642a29eb95af7cb09f0b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
        v16 .= Inf
        for v33 = 1:v20
            v16[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],v1[v33]),v1[v33],Inf)
        end
        for v34 = 1:v31
            if !isequal(v16[v34],Inf)
                v0[v34] := v1[v34]
            end
        end
        v17 .= Inf
        for v35 = 1:v31
            if !isequal(v16[v35],Inf)
                for v36 = 1:v23
                    if !isequal((v16[v35] + v2[v36,v35]),Inf)
                        v17[v36] <<min>>= (v16[v35] + v2[v36,v35])
                    end
                end
            end
        end
        for v37 = 1:v32
            v3[v37] <<min>>= v17[v37]
        end
        v1 .= Inf
        for v38 = 1:v24
            v1[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v38] >= v4[]),(v3[v38] < v5[])),v3[v38],Inf)
        end
        v18 .= 0
        for v39 = 1:v21
            v18[] += !isequal(v1[v39],v0[v39])
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v16,v12,v13,v19,v14,v5,v4,v15,v3
    end
end)

# block kernel 61
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_nnz#11790 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11759_to_sparse#11789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_to_sparse#11789, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_6cd1a9ab2598432db9c74aa4adff29c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        v16 .= 0
        for v32 = 1:v30
            v16[] += !isequal(v15[v32],Inf)
        end
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 62
# arguments: #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_4939e54dc4744157bbef7acac3c34ec5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 63
# arguments: #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_2b0ada7f5a8440e38de379b1bf4b9e4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            if !isequal(ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf),Inf)
                v15[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf)
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 64
# arguments: ##active#11759_stored#11791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2290f9fef6a046f8a1522ef3d4d6cdd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 65
# arguments: ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_7f318e29feb7465283654035a23c5104(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 66
# arguments: ##active#11759_use_dense#11788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11759_use_dense#11788, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9b24970728ad46eba8c18b730f563b3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 67
# arguments: #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket_prev#11725, #D_reached#11749, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_f26fbf8ac4ba46f0ac44b6dd890743db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        for v31 = 1:v18
            if !isequal(v0[v31],Inf)
                v2[v31] := v1[v31]
            end
        end
        v17 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],Inf)
                for v33 = 1:v22
                    if !isequal((v0[v32] + v3[v33,v32]),Inf)
                        v17[v33] <<min>>= (v0[v32] + v3[v33,v32])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 68
# arguments: ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket_prev#11725, #D_reached#11749, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_b49046626e6e4608960fc470c8de0871(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        for v31 = 1:v18
            if !isequal(v0[v31],Inf)
                v2[v31] := v1[v31]
            end
        end
        v17 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],Inf)
                for v33 = 1:v22
                    if !isequal((v0[v32] + v3[v33,v32]),Inf)
                        v17[v33] <<min>>= (v0[v32] + v3[v33,v32])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#11725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11746 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_dense#11787, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #D_bucket_prev#11725, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11753, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_8db52da5ca8a4022a77e7bbbb530f688(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
        for v33 = 1:v21
            v0[v33] <<min>>= v1[v33]
        end
        v17 .= Inf
        for v34 = 1:v20
            v17[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v34] >= v2[]),(v0[v34] < v3[])),v0[v34],Inf)
        end
        v18 .= 0
        for v35 = 1:v32
            v18[] += !isequal(v17[v35],v4[v35])
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v5,v6,v7,v8,v9,v17,v4,v10,v11,v12,v13,v14,v19,v15,v3,v2,v16,v0
    end
end)

# block kernel 70
# arguments: ##active#11759_in_dense#11787 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11759_in_alt#11792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11759_alt#11785, ##active#11759_in_alt#11792, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6a9add2229094d9496d11406b4faef3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 71
# arguments: ##active#11759_alt#11785 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #hi#11748, #lo#11747, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_08b9fd5a090a479da1bbfdd61a497568(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 72
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_d1a47801c9a348c190237ac5e86f52c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v1[]),(v0[v24] < v2[])),v0[v24],Inf)
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 73
# arguments: ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_nnz#11798 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11761_use_dense#11796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11761_to_sparse#11797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_to_sparse#11797, ##active#11761_use_dense#11796, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_bcbd963a05c94b23a24e9ebc22fd5f99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
        v10 .= Inf
        for v24 = 1:v14
            v10[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v23
            v11[] += !isequal(v10[v25],Inf)
        end
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 74
# arguments: #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_use_dense#11796 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_use_dense#11796, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_b575c5e1b6f546d48b4408541616bf93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 75
# arguments: ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_58f48b0c81c548219cbed893a0b98c75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v21 = 1:v11
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 76
# arguments: ##active#11761_stored#11799 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_use_dense#11796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_use_dense#11796, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_765b494ebc434849b7f66553b1ecaec6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 77
# arguments: ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_use_dense#11796 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_use_dense#11796, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_ac2d2f6a70ee49a891f61759fca25420(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 78
# arguments: ##active#11761_use_dense#11796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, ##active#11761_use_dense#11796, #D_bucket#11724, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bf2ef4aebab74e3f86613d19a342fb3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 79
# arguments: #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#11751 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_reached_heavy#11751, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_eddc54663e3b4f888ce93638b4cc884b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v12[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v2,v4,v5,v12,v3,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 80
# arguments: ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#11724 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#11751 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #D_reached_heavy#11751, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_97534e0fec634ee98de120e6b8dbb5e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v12[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 81
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#11751 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#11744 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#11723 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#11722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#11724_prev#11760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_alt#11793 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#11731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11728 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#11745 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#11724_prev#11760, ##active#11761_alt#11793, ##active#11761_in_dense#11795, #G_H#11731, #G_L#11728, #active#11759, #active#11761, #bucket#11744, #condition#11754, #delta#11722, #start#11723, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_213688eb4ee147e48bfcb78154fc626c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v24 = 1:v15
            v0[v24] <<min>>= v1[v24]
        end
        v2[] += 1
        v12 .= 0
        for v25 = 1:v14
            v12[] += Finch.and((v0[v25] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v25],Inf))
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v5,v6,v7,v8,v9,v10,v11,v2,v13,v4,v3,v0
    end
end)

# block kernel 82
# arguments: ##active#11761_in_dense#11795 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11761_in_alt#11800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11761_in_alt#11800, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_640670002f764f0d88f084dd3c6f61a8(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#11823 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#11823, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2144af2edd3a4a32bc16e678cee58309(v0,v1,v2)
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11768 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#11762, #init_arg#11768, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_bf11fb0b197d4bbb9426de3923aa4157(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 85
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11802 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#11762, #init_arg#11802, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v8 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_c42b31bc29554a7780ab9eb219fe8a98(v0,v1,v2,v3,v4,v5,v6,v8,v11)
        v4 .= Inf
        for v12 = 1:v6
            if !isequal(v0[v12],Inf)
                for v13 = 1:v8
                    v4[v13] <<min>>= (v0[v12] + v1[v13,v12])
                end
            end
        end
        for v14 = 1:v11
            v0[v14] <<min>>= v4[v14]
        end
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v5,v0,v1
    end
end)

# block kernel 86
# arguments: ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#11816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11763_alt#11801, ##active#11763_in_dense#11803, #D_prev#11762, #changed#11816, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0d8386fe47bd4d228a74e66fa861a0cf(v0,v1,v2,v3,v4,v5)
        v4[] <<Finch.initwrite(false)>>= true
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 87
# arguments: #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#11809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11763_alt#11801, ##active#11763_in_dense#11803, #D_prev#11762, #active#11763, #changed#11809, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v11 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_439a41720e4e40aa8bf59a6e8f3f3de2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v11,v13,v14)
        v5 .= Inf
        for v15 = 1:v8
            v5[v15] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v15],v1[v15]),v1[v15],Inf)
        end
        for v16 = 1:v13
            if !isequal(v5[v16],Inf)
                v0[v16] := v1[v16]
            end
        end
        v6 .= Inf
        for v17 = 1:v13
            if !isequal(v5[v17],Inf)
                for v18 = 1:v11
                    v6[v18] <<min>>= (v5[v17] + v2[v18,v17])
                end
            end
        end
        for v19 = 1:v14
            v1[v19] <<min>>= v6[v19]
        end
        v7[] <<Finch.initwrite(false)>>= true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 88
# arguments: #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_in_dense#11803, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_df6e25c09af14338867432cd609fae13(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 89
# arguments: #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_nnz#11806 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11763_use_dense#11804 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11763_to_sparse#11805 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_to_sparse#11805, ##active#11763_use_dense#11804, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_1a886a69a1344f42940aa291dd6b1821(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v5 .= Inf
        for v16 = 1:v9
            v5[v16] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v16],v1[v16]),v1[v16],Inf)
        end
        v6 .= 0
        for v17 = 1:v15
            v6[] += !isequal(v5[v17],Inf)
        end
        v7[] <<Finch.initwrite(false)>>= (v6[] > (0.1 * finch_size(v5,0)))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 90
# arguments: #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_use_dense#11804 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_use_dense#11804, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_8cd8ae4c49104d298ea07ada34bfb26d(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            if !isequal(v0[v14],Inf)
                v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 91
# arguments: #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_ed7e6e822e5a43db93405a85775519ac(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            if !isequal(ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf),Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf)
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 92
# arguments: ##active#11763_stored#11807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11763_use_dense#11804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_use_dense#11804, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_255e154834144059aa6974f1d8f5c8e3(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 93
# arguments: ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_use_dense#11804 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_use_dense#11804, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_253c47931fdd43ad9b594e5b6f0c69f1(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 94
# arguments: ##active#11763_use_dense#11804 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_in_dense#11803, ##active#11763_use_dense#11804, #D_prev#11762, #active#11763, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7991a27d6e1944dbafe14db382d30ffa(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 95
# arguments: #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_in_dense#11803, #D_prev#11762, #active#11763, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_5d59a438d08744b9ab4f6819a3fd6428(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 96
# arguments: ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11762_prev#11810, ##active#11763_alt#11801, ##active#11763_in_dense#11803, #D_prev#11762, #active#11763, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c65b293ffd814e21adf160498583f4cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 97
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11762_prev#11810 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_alt#11801 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11763 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11762_changed#11812 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#11815 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#11809 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11763_alt#11801, ##active#11763_in_dense#11803, #D_prev#11762, #active#11763, #changed#11809, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_30db14f5a60a44c58011fe51e5420b8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v19 = 1:v12
            v0[v19] <<min>>= v1[v19]
        end
        v8 .= false
        for v20 = 1:v13
            v8[] |= !isequal(v2[v20],v3[v20])
        end
        v9 .= false
        for v21 = 1:v11
            v9[] |= !isequal(v0[v21],v2[v21])
        end
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 98
# arguments: ##active#11763_in_dense#11803 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11763_in_alt#11808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11763_in_alt#11808, D
# reuses kernel_640670002f764f0d88f084dd3c6f61a8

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
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_11720, D, _ok_11756, _condition_11757, _delta_11722, _start_11723, _init_arg_11726, _D_bucket_11724, _ok_11734, _condition_11755, _bucket_11735, _remaining_11736, _condition_11743, _init_arg_11764, _active_11758, _lo_11738, _hi_11739, _count_11737, _condition_11742, _D_bucket_prev_11725, _D_reached_11740, _init_arg_11770, __active_11758_alt_11769, __active_11758_in_dense_11771, __active_11758_nnz_11774, __active_11758_use_dense_11772, __active_11758_to_sparse_11773, __active_11758_stored_11775, __active_11758_in_alt_11776, _G_L_11728, _G_H_11731, _bucket_11744, _remaining_11745, _condition_11754, _lo_11747, _hi_11748, _count_11746, _condition_11753, _init_arg_11766, _active_11759, _D_reached_11749, _init_arg_11778, __active_11759_alt_11777, __active_11759_in_dense_11779, __active_11759_nnz_11782, __active_11759_use_dense_11780, __active_11759_to_sparse_11781, __active_11759_stored_11783, __active_11759_in_alt_11784, __D_bucket_11724_prev_11760, _init_arg_11767, _active_11761, _D_reached_heavy_11751, _init_arg_11765, _init_arg_11794, __active_11761_alt_11793, __active_11761_in_dense_11795, _init_arg_11786, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11759_nnz_11790, __active_11759_use_dense_11788, __active_11759_to_sparse_11789, __active_11759_stored_11791, __active_11759_in_alt_11792, __active_11761_nnz_11798, __active_11761_use_dense_11796, __active_11761_to_sparse_11797, __active_11761_stored_11799, __active_11761_in_alt_11800, _changed_11823, _D_prev_11762, _init_arg_11768, _active_11763, D_new, _init_arg_11802, __active_11763_alt_11801, __active_11763_in_dense_11803, _changed_11816, _changed_11809, __D_prev_11762_prev_11810, __active_11763_nnz_11806, __active_11763_use_dense_11804, __active_11763_to_sparse_11805, __active_11763_stored_11807, __D_prev_11762_changed_11812, _D_changed_11815, __active_11763_in_alt_11808
    glam_args = (G, source, )
    _init_arg_11720 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_11720, G, source, ) = kernel_c605fab1e333455c9bd5cc36335fa2eb(G, source, _init_arg_11720)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11720[]))), Int(_init_arg_11720[])))
    _init_arg_11720 = glam_release!(_init_arg_11720, glam_args)
    _ok_11756 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_11757 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_11757, D, G, ) = kernel_dfb306e6b8ea4cff970aa2ea3ecf4ceb(D, source, G, _ok_11756, _condition_11757, finch_size(G, 0), finch_size(G, 1))
    _ok_11756 = glam_release!(_ok_11756, glam_args)
    if _condition_11757[]
        _condition_11757 = glam_release!(_condition_11757, glam_args)
        _delta_11722 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_11723 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_11726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_11722, _init_arg_11726, _start_11723, D, G, ) = kernel_d2191afc13194f3dbab27626d49a4e5d(D, G, _delta_11722, _start_11723, _init_arg_11726, finch_size(D, 0))
        _D_bucket_11724 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11726[]))), Int(_init_arg_11726[])))
        _init_arg_11726 = glam_release!(_init_arg_11726, glam_args)
        _ok_11734 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_11755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_11724, _condition_11755, _delta_11722, _start_11723, D, G, ) = kernel_6129995e891f4d5489d3c568756b06d7(G, _delta_11722, _D_bucket_11724, _start_11723, D, _ok_11734, _condition_11755, finch_size(G, 0), finch_size(G, 1))
        _ok_11734 = glam_release!(_ok_11734, glam_args)
        if _condition_11755[]
            _condition_11755 = glam_release!(_condition_11755, glam_args)
            _bucket_11735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_11736 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_11743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_11764 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_11735, _condition_11743, _delta_11722, _init_arg_11764, _start_11723, D, G, ) = kernel_693fa135b35b4add86d602b7fdb2a435(_D_bucket_11724, _delta_11722, _start_11723, D, G, _bucket_11735, _remaining_11736, _condition_11743, _init_arg_11764)
            _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
            _remaining_11736 = glam_release!(_remaining_11736, glam_args)
            _active_11758 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11764[]))), Int(_init_arg_11764[])))
            _init_arg_11764 = glam_release!(_init_arg_11764, glam_args)
            while _condition_11743[]
                _condition_11743 = glam_release!(_condition_11743, glam_args)
                _lo_11738 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_11739 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_11737 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_11724, _active_11758, _bucket_11735, _condition_11742, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_4b8a892bb1e34233a46ecc2d29dd9f6e(_start_11723, _bucket_11735, _delta_11722, D, _active_11758, G, _lo_11738, _hi_11739, _D_bucket_11724, _count_11737, _condition_11742, finch_size(D, 0), finch_size(_D_bucket_11724, 0))
                _count_11737 = glam_release!(_count_11737, glam_args)
                while _condition_11742[]
                    _condition_11742 = glam_release!(_condition_11742, glam_args)
                    _D_bucket_prev_11725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_11724, 0), ))
                    _D_reached_11740 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_11724, 0), ))
                    _count_11737 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_11742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_11770 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_bucket_prev_11725, _D_bucket_11724 = _D_bucket_11724, _D_bucket_prev_11725
                    (_D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _condition_11742, _delta_11722, _hi_11739, _init_arg_11770, _lo_11738, _start_11723, D, G, ) = kernel_81b7696a74d848189733975f348627c0(_D_bucket_11724, G, D, _lo_11738, _hi_11739, _active_11758, _bucket_11735, _delta_11722, _start_11723, _D_bucket_prev_11725, _D_reached_11740, _count_11737, _condition_11742, _init_arg_11770, finch_size(_D_bucket_11724, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_11725, 0), finch_size(_D_reached_11740, 0))
                    _D_reached_11740 = glam_release!(_D_reached_11740, glam_args)
                    _count_11737 = glam_release!(_count_11737, glam_args)
                    __active_11758_alt_11769 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11770[]))), Int(_init_arg_11770[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11770[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_11770 = glam_release!(_init_arg_11770, glam_args)
                    __active_11758_in_dense_11771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_11758_alt_11769, __active_11758_in_dense_11771, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _condition_11742, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_af118a1bdea6495186e99e859d695866(__active_11758_alt_11769, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _condition_11742, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, __active_11758_in_dense_11771)
                    while _condition_11742[]
                        _condition_11742 = glam_release!(_condition_11742, glam_args)
                        _active_11758 = glam_release!(_active_11758, glam_args)
                        _active_11758 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                        _D_reached_11740 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                        _count_11737 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_11742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_11758_alt_11769, __active_11758_in_dense_11771, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _condition_11742, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_36e8e3b1b6f24597a2a333f721349d64(_D_bucket_prev_11725, _D_bucket_11724, G, D, _lo_11738, _hi_11739, __active_11758_alt_11769, __active_11758_in_dense_11771, _bucket_11735, _delta_11722, _start_11723, _active_11758, _D_reached_11740, _count_11737, _condition_11742, finch_size(_D_bucket_prev_11725, 0), finch_size(_D_bucket_11724, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_active_11758, 0), finch_size(_D_reached_11740, 0))
                        _D_reached_11740 = glam_release!(_D_reached_11740, glam_args)
                        _count_11737 = glam_release!(_count_11737, glam_args)
                        while _condition_11742[]
                            _condition_11742 = glam_release!(_condition_11742, glam_args)
                            if __active_11758_in_dense_11771[]
                                __active_11758_in_dense_11771 = glam_release!(__active_11758_in_dense_11771, glam_args)
                                _active_11758 = glam_release!(_active_11758, glam_args)
                                _active_11758 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                                __active_11758_nnz_11774 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_11758_use_dense_11772 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_11758_to_sparse_11773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_11758_alt_11769, __active_11758_to_sparse_11773, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_021cce93ace04c6e820a7c568d28ac1e(_D_bucket_prev_11725, _D_bucket_11724, __active_11758_alt_11769, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, _active_11758, __active_11758_nnz_11774, __active_11758_use_dense_11772, __active_11758_to_sparse_11773, finch_size(_D_bucket_prev_11725, 0), finch_size(_active_11758, 0))
                                __active_11758_nnz_11774 = glam_release!(__active_11758_nnz_11774, glam_args)
                                if __active_11758_to_sparse_11773[]
                                    __active_11758_to_sparse_11773 = glam_release!(__active_11758_to_sparse_11773, glam_args)
                                    __active_11758_alt_11769 = glam_release!(__active_11758_alt_11769, glam_args)
                                    __active_11758_alt_11769 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_11758, 0), ))
                                    (__active_11758_alt_11769, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_0d3742a49dba445999c687f0c2bda3c8(_active_11758, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, __active_11758_alt_11769, finch_size(_active_11758, 0))
                                else
                                    __active_11758_to_sparse_11773 = glam_release!(__active_11758_to_sparse_11773, glam_args)
                                end
                            else
                                __active_11758_in_dense_11771 = glam_release!(__active_11758_in_dense_11771, glam_args)
                                __active_11758_alt_11769 = glam_release!(__active_11758_alt_11769, glam_args)
                                __active_11758_alt_11769 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                                (__active_11758_alt_11769, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_d2366755d09843f1a22aa67eda4e23bc(_D_bucket_prev_11725, _D_bucket_11724, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, __active_11758_alt_11769, finch_size(_D_bucket_prev_11725, 0))
                                __active_11758_stored_11775 = glam_dimension_size(__active_11758_alt_11769, 0)
                                __active_11758_use_dense_11772 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_11758_alt_11769, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_7199c66b875c42389be21811a299f8ed(__active_11758_stored_11775, __active_11758_alt_11769, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, __active_11758_use_dense_11772)
                                __active_11758_stored_11775 = glam_release!(__active_11758_stored_11775, glam_args)
                                if __active_11758_use_dense_11772[]
                                    _active_11758 = glam_release!(_active_11758, glam_args)
                                    _active_11758 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11758_alt_11769, 0), ))
                                    (__active_11758_alt_11769, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_504b75e46fbe4a2bb4a552a80afca11d(__active_11758_alt_11769, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, _active_11758, finch_size(__active_11758_alt_11769, 0))
                                end
                            end
                            __active_11758_in_dense_11771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_11758_alt_11769, __active_11758_in_dense_11771, __active_11758_use_dense_11772, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_e8433cc7047c40f9a3256d37ae374840(__active_11758_use_dense_11772, __active_11758_alt_11769, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, __active_11758_in_dense_11771)
                            if __active_11758_use_dense_11772[]
                                __active_11758_use_dense_11772 = glam_release!(__active_11758_use_dense_11772, glam_args)
                                _D_reached_11740 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_11758_alt_11769, __active_11758_in_dense_11771, _D_bucket_prev_11725, _D_reached_11740, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_ae4b794c78af4c4c82f39a8d6d2d447c(_active_11758, _D_bucket_11724, _D_bucket_prev_11725, G, __active_11758_alt_11769, __active_11758_in_dense_11771, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, _D_reached_11740, finch_size(_active_11758, 0), finch_size(G, 1))
                                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                            else
                                __active_11758_use_dense_11772 = glam_release!(__active_11758_use_dense_11772, glam_args)
                                _D_reached_11740 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_11758_alt_11769, __active_11758_in_dense_11771, _D_bucket_prev_11725, _D_reached_11740, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_9d8d8378a9864b6aa14dcc4d9cee4b15(__active_11758_alt_11769, _D_bucket_11724, _D_bucket_prev_11725, G, __active_11758_in_dense_11771, _active_11758, _bucket_11735, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, _D_reached_11740, finch_size(__active_11758_alt_11769, 0), finch_size(G, 1))
                                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                            end
                            _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_11737 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_11742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_11758_alt_11769, __active_11758_in_dense_11771, _D_bucket_11724, _D_bucket_prev_11725, _active_11758, _bucket_11735, _condition_11742, _delta_11722, _hi_11739, _lo_11738, _start_11723, D, G, ) = kernel_3ec554c0795a4dd6b3ad93db9e2049c3(D, _D_reached_11740, _lo_11738, _hi_11739, _D_bucket_prev_11725, __active_11758_alt_11769, __active_11758_in_dense_11771, _active_11758, _bucket_11735, _delta_11722, _start_11723, G, _D_bucket_11724, _count_11737, _condition_11742, finch_size(D, 0), finch_size(_D_reached_11740, 0), finch_size(_D_bucket_11724, 0))
                            _D_reached_11740 = glam_release!(_D_reached_11740, glam_args)
                            _count_11737 = glam_release!(_count_11737, glam_args)
                        end
                        _condition_11742 = glam_release!(_condition_11742, glam_args)
                        break
                    end
                    _condition_11742 = glam_release!(_condition_11742, glam_args)
                    __active_11758_in_alt_11776 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_11758_alt_11769, __active_11758_in_alt_11776, _active_11758, _bucket_11735, _delta_11722, _start_11723, D, G, ) = kernel_9018f759794a4393bb6bc83c458a3fe5(__active_11758_in_dense_11771, __active_11758_alt_11769, _active_11758, _bucket_11735, _delta_11722, _start_11723, D, G, __active_11758_in_alt_11776)
                    __active_11758_in_dense_11771 = glam_release!(__active_11758_in_dense_11771, glam_args)
                    _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                    _D_bucket_prev_11725 = glam_release!(_D_bucket_prev_11725, glam_args)
                    _hi_11739 = glam_release!(_hi_11739, glam_args)
                    _lo_11738 = glam_release!(_lo_11738, glam_args)
                    if __active_11758_in_alt_11776[]
                        __active_11758_in_alt_11776 = glam_release!(__active_11758_in_alt_11776, glam_args)
                        _active_11758 = glam_release!(_active_11758, glam_args)
                        _active_11758 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11758_alt_11769, 0), ))
                        (_active_11758, _bucket_11735, _delta_11722, _start_11723, D, G, ) = kernel_563915e5729948539eb86ee09fa45db0(__active_11758_alt_11769, _bucket_11735, _delta_11722, _start_11723, D, G, _active_11758, finch_size(__active_11758_alt_11769, 0))
                        __active_11758_alt_11769 = glam_release!(__active_11758_alt_11769, glam_args)
                    else
                        __active_11758_in_alt_11776 = glam_release!(__active_11758_in_alt_11776, glam_args)
                        __active_11758_alt_11769 = glam_release!(__active_11758_alt_11769, glam_args)
                    end
                    break
                end
                _condition_11742 = glam_release!(_condition_11742, glam_args)
                _remaining_11736 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_11758, _bucket_11735, _condition_11743, _delta_11722, _start_11723, D, G, ) = kernel_2732579ce3c948d18d23d6a297967cbd(_bucket_11735, D, _start_11723, _delta_11722, _active_11758, G, _remaining_11736, _condition_11743, finch_size(D, 0))
                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                _hi_11739 = glam_release!(_hi_11739, glam_args)
                _lo_11738 = glam_release!(_lo_11738, glam_args)
                _remaining_11736 = glam_release!(_remaining_11736, glam_args)
            end
            _condition_11743 = glam_release!(_condition_11743, glam_args)
            _active_11758 = glam_release!(_active_11758, glam_args)
            _bucket_11735 = glam_release!(_bucket_11735, glam_args)
            _delta_11722 = glam_release!(_delta_11722, glam_args)
            _start_11723 = glam_release!(_start_11723, glam_args)
        else
            _condition_11755 = glam_release!(_condition_11755, glam_args)
            _G_L_11728 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_11731 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_11744 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_11745 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_11754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_11731, _G_L_11728, _bucket_11744, _condition_11754, _delta_11722, _start_11723, D, ) = kernel_ba23b6df71e84985b82efbee2e378dea(_delta_11722, G, _start_11723, D, _G_L_11728, _G_H_11731, _bucket_11744, _remaining_11745, _condition_11754, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
            _remaining_11745 = glam_release!(_remaining_11745, glam_args)
            while _condition_11754[]
                _condition_11754 = glam_release!(_condition_11754, glam_args)
                _lo_11747 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_11748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_11724, _G_H_11731, _G_L_11728, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_15a387fca799499b976eb52ab073b47a(_start_11723, _bucket_11744, _delta_11722, D, _G_H_11731, _G_L_11728, _lo_11747, _hi_11748, _D_bucket_11724, _count_11746, _condition_11753, finch_size(D, 0), finch_size(_D_bucket_11724, 0))
                _count_11746 = glam_release!(_count_11746, glam_args)
                while _condition_11753[]
                    _condition_11753 = glam_release!(_condition_11753, glam_args)
                    _D_bucket_prev_11725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_11724, 0), ))
                    _init_arg_11766 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _init_arg_11766, _lo_11747, _start_11723, D, ) = kernel_f57a297189e343caa5993b04304a9797(_D_bucket_11724, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_bucket_prev_11725, _init_arg_11766, finch_size(_D_bucket_11724, 0))
                    _active_11759 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11766[]))), Int(_init_arg_11766[])))
                    _init_arg_11766 = glam_release!(_init_arg_11766, glam_args)
                    _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_11724, 0), ))
                    _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_11778 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _init_arg_11778, _lo_11747, _start_11723, D, ) = kernel_43cf1479ff6c431498660aae79801ea3(_D_bucket_11724, _G_L_11728, D, _lo_11747, _hi_11748, _D_bucket_prev_11725, _active_11759, _G_H_11731, _bucket_11744, _delta_11722, _start_11723, _D_reached_11749, _count_11746, _condition_11753, _init_arg_11778, finch_size(_D_bucket_11724, 0), finch_size(_G_L_11728, 1), finch_size(D, 0), finch_size(_D_reached_11749, 0))
                    _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                    _active_11759 = glam_release!(_active_11759, glam_args)
                    _count_11746 = glam_release!(_count_11746, glam_args)
                    __active_11759_alt_11777 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11778[]))), Int(_init_arg_11778[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11778[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_11778 = glam_release!(_init_arg_11778, glam_args)
                    __active_11759_in_dense_11779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_11759_alt_11777, __active_11759_in_dense_11779, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_673b23d5d6b344a0b3b18ff28d18b5a1(__active_11759_alt_11777, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_dense_11779)
                    while _condition_11753[]
                        _condition_11753 = glam_release!(_condition_11753, glam_args)
                        _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                        _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                        _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_11759_alt_11777, __active_11759_in_dense_11779, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_7d809cdf6bea44d7b3a5c2ce8a6535d4(_D_bucket_prev_11725, _D_bucket_11724, _G_L_11728, D, _lo_11747, _hi_11748, __active_11759_alt_11777, __active_11759_in_dense_11779, _G_H_11731, _bucket_11744, _delta_11722, _start_11723, _active_11759, _D_reached_11749, _count_11746, _condition_11753, finch_size(_D_bucket_prev_11725, 0), finch_size(_D_bucket_11724, 0), finch_size(_G_L_11728, 1), finch_size(D, 0), finch_size(_active_11759, 0), finch_size(_D_reached_11749, 0))
                        _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                        _count_11746 = glam_release!(_count_11746, glam_args)
                        while _condition_11753[]
                            _condition_11753 = glam_release!(_condition_11753, glam_args)
                            if __active_11759_in_dense_11779[]
                                __active_11759_in_dense_11779 = glam_release!(__active_11759_in_dense_11779, glam_args)
                                _active_11759 = glam_release!(_active_11759, glam_args)
                                _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                                __active_11759_nnz_11782 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_11759_use_dense_11780 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_11759_to_sparse_11781 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_11759_alt_11777, __active_11759_to_sparse_11781, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_8ea3d0a8bbe54833b47818dbe272e12e(_D_bucket_prev_11725, _D_bucket_11724, __active_11759_alt_11777, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, __active_11759_nnz_11782, __active_11759_use_dense_11780, __active_11759_to_sparse_11781, finch_size(_D_bucket_prev_11725, 0), finch_size(_active_11759, 0))
                                __active_11759_nnz_11782 = glam_release!(__active_11759_nnz_11782, glam_args)
                                if __active_11759_to_sparse_11781[]
                                    __active_11759_to_sparse_11781 = glam_release!(__active_11759_to_sparse_11781, glam_args)
                                    __active_11759_alt_11777 = glam_release!(__active_11759_alt_11777, glam_args)
                                    __active_11759_alt_11777 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_11759, 0), ))
                                    (__active_11759_alt_11777, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_7a46d3b29d374f17b676ddda094a5263(_active_11759, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_alt_11777, finch_size(_active_11759, 0))
                                else
                                    __active_11759_to_sparse_11781 = glam_release!(__active_11759_to_sparse_11781, glam_args)
                                end
                            else
                                __active_11759_in_dense_11779 = glam_release!(__active_11759_in_dense_11779, glam_args)
                                __active_11759_alt_11777 = glam_release!(__active_11759_alt_11777, glam_args)
                                __active_11759_alt_11777 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                                (__active_11759_alt_11777, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_3198781c826d4b5286227d3496f82172(_D_bucket_prev_11725, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_alt_11777, finch_size(_D_bucket_prev_11725, 0))
                                __active_11759_stored_11783 = glam_dimension_size(__active_11759_alt_11777, 0)
                                __active_11759_use_dense_11780 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_11759_alt_11777, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_f4142a636708431fb33c32a7c5219575(__active_11759_stored_11783, __active_11759_alt_11777, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_use_dense_11780)
                                __active_11759_stored_11783 = glam_release!(__active_11759_stored_11783, glam_args)
                                if __active_11759_use_dense_11780[]
                                    _active_11759 = glam_release!(_active_11759, glam_args)
                                    _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11759_alt_11777, 0), ))
                                    (__active_11759_alt_11777, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_44772244bb744b76afe6c3aaa92afd48(__active_11759_alt_11777, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, finch_size(__active_11759_alt_11777, 0))
                                end
                            end
                            __active_11759_in_dense_11779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_11759_alt_11777, __active_11759_in_dense_11779, __active_11759_use_dense_11780, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_4e823b7639fa42439226400cd653dbc6(__active_11759_use_dense_11780, __active_11759_alt_11777, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_dense_11779)
                            if __active_11759_use_dense_11780[]
                                __active_11759_use_dense_11780 = glam_release!(__active_11759_use_dense_11780, glam_args)
                                _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_11728, 1), ))
                                (__active_11759_alt_11777, __active_11759_in_dense_11779, _D_bucket_prev_11725, _D_reached_11749, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_5c0c25ed72364e83a19126536f43203f(_active_11759, _D_bucket_11724, _D_bucket_prev_11725, _G_L_11728, __active_11759_alt_11777, __active_11759_in_dense_11779, _G_H_11731, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_reached_11749, finch_size(_active_11759, 0), finch_size(_G_L_11728, 1))
                                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                            else
                                __active_11759_use_dense_11780 = glam_release!(__active_11759_use_dense_11780, glam_args)
                                _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_11728, 1), ))
                                (__active_11759_alt_11777, __active_11759_in_dense_11779, _D_bucket_prev_11725, _D_reached_11749, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_61f6cf516ff04b0fb42bd86181764c02(__active_11759_alt_11777, _D_bucket_11724, _D_bucket_prev_11725, _G_L_11728, __active_11759_in_dense_11779, _G_H_11731, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_reached_11749, finch_size(__active_11759_alt_11777, 0), finch_size(_G_L_11728, 1))
                                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                            end
                            _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_11759_alt_11777, __active_11759_in_dense_11779, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_36c0276d7d494ff5bdbe8a40f2d110f5(D, _D_reached_11749, _lo_11747, _hi_11748, _D_bucket_prev_11725, __active_11759_alt_11777, __active_11759_in_dense_11779, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _start_11723, _D_bucket_11724, _count_11746, _condition_11753, finch_size(D, 0), finch_size(_D_reached_11749, 0), finch_size(_D_bucket_11724, 0))
                            _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                            _count_11746 = glam_release!(_count_11746, glam_args)
                        end
                        _condition_11753 = glam_release!(_condition_11753, glam_args)
                        break
                    end
                    _condition_11753 = glam_release!(_condition_11753, glam_args)
                    __active_11759_in_alt_11784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_11759_in_alt_11784, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_d2cc56904bdd4c82b7b5554cec144c7e(__active_11759_in_dense_11779, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_alt_11784)
                    __active_11759_alt_11777 = glam_release!(__active_11759_alt_11777, glam_args)
                    __active_11759_in_dense_11779 = glam_release!(__active_11759_in_dense_11779, glam_args)
                    _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                    _D_bucket_prev_11725 = glam_release!(_D_bucket_prev_11725, glam_args)
                    _active_11759 = glam_release!(_active_11759, glam_args)
                    if __active_11759_in_alt_11784[]
                        __active_11759_in_alt_11784 = glam_release!(__active_11759_in_alt_11784, glam_args)
                    else
                        __active_11759_in_alt_11784 = glam_release!(__active_11759_in_alt_11784, glam_args)
                    end
                    break
                end
                _condition_11753 = glam_release!(_condition_11753, glam_args)
                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_11724_prev_11760 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_11767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_11724_prev_11760, _D_bucket_11724, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _init_arg_11767, _start_11723, D, ) = kernel_cab4fac1b8f04993944e7ba328e3190e(D, _lo_11747, _hi_11748, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _start_11723, _D_bucket_11724, __D_bucket_11724_prev_11760, _init_arg_11767, finch_size(D, 0), finch_size(_D_bucket_11724, 0))
                _hi_11748 = glam_release!(_hi_11748, glam_args)
                _lo_11747 = glam_release!(_lo_11747, glam_args)
                _active_11761 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11767[]))), Int(_init_arg_11767[])))
                _init_arg_11767 = glam_release!(_init_arg_11767, glam_args)
                _D_reached_heavy_11751 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_11731, 1), ))
                _remaining_11745 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_11765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_11724_prev_11760, _G_H_11731, _G_L_11728, _active_11761, _bucket_11744, _condition_11754, _delta_11722, _init_arg_11765, _start_11723, D, ) = kernel_6fe46f0be05346adac9c3727056c8f3d(_D_bucket_11724, _G_H_11731, D, _bucket_11744, _start_11723, _delta_11722, __D_bucket_11724_prev_11760, _G_L_11728, _active_11761, _D_reached_heavy_11751, _remaining_11745, _condition_11754, _init_arg_11765, finch_size(_D_bucket_11724, 0), finch_size(_G_H_11731, 1), finch_size(D, 0), finch_size(_D_reached_heavy_11751, 0))
                _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                _D_reached_heavy_11751 = glam_release!(_D_reached_heavy_11751, glam_args)
                _remaining_11745 = glam_release!(_remaining_11745, glam_args)
                _active_11759 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11765[]))), Int(_init_arg_11765[])))
                _init_arg_11765 = glam_release!(_init_arg_11765, glam_args)
                _init_arg_11794 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_11724_prev_11760, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11754, _delta_11722, _init_arg_11794, _start_11723, D, ) = kernel_595ec29da8174470b80339bd37f30eb6(_active_11761, __D_bucket_11724_prev_11760, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11754, _delta_11722, _start_11723, D, _init_arg_11794)
                _active_11761 = glam_release!(_active_11761, glam_args)
                __active_11761_alt_11793 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11794[]))), Int(_init_arg_11794[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11794[])), Finch.PlusOneVector(Int64[])))
                _init_arg_11794 = glam_release!(_init_arg_11794, glam_args)
                __active_11761_in_dense_11795 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11754, _delta_11722, _start_11723, D, ) = kernel_c4d979bcd12d4a48ab96de0ffbdbe881(__D_bucket_11724_prev_11760, __active_11761_alt_11793, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11754, _delta_11722, _start_11723, D, __active_11761_in_dense_11795)
                while _condition_11754[]
                    _condition_11754 = glam_release!(_condition_11754, glam_args)
                    _lo_11747 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_11748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_32fbe3f3b68740c882a32a21542992e5(_start_11723, _bucket_11744, _delta_11722, D, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _lo_11747, _hi_11748, _D_bucket_11724, _count_11746, _condition_11753, finch_size(D, 0), finch_size(_D_bucket_11724, 0))
                    _count_11746 = glam_release!(_count_11746, glam_args)
                    while _condition_11753[]
                        _condition_11753 = glam_release!(_condition_11753, glam_args)
                        _D_bucket_prev_11725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_11724, 0), ))
                        _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_11724, 0), ))
                        _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_11786 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_11725, _D_bucket_11724 = _D_bucket_11724, _D_bucket_prev_11725
                        (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _init_arg_11786, _lo_11747, _start_11723, D, ) = kernel_02bf2c769a1945c2abd2ede99268bc30(_D_bucket_11724, _G_L_11728, D, _lo_11747, _hi_11748, _active_11759, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _bucket_11744, _delta_11722, _start_11723, _D_bucket_prev_11725, _D_reached_11749, _count_11746, _condition_11753, _init_arg_11786, finch_size(_D_bucket_11724, 0), finch_size(_G_L_11728, 1), finch_size(D, 0), finch_size(_D_bucket_prev_11725, 0), finch_size(_D_reached_11749, 0))
                        _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                        _count_11746 = glam_release!(_count_11746, glam_args)
                        __active_11759_alt_11785 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11786[]))), Int(_init_arg_11786[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11786[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_11786 = glam_release!(_init_arg_11786, glam_args)
                        __active_11759_in_dense_11787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_befbf197f4834e9d90597e7a97ef5b09(__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_dense_11787)
                        while _condition_11753[]
                            _condition_11753 = glam_release!(_condition_11753, glam_args)
                            _active_11759 = glam_release!(_active_11759, glam_args)
                            _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                            _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                            _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_3d407a855b7f43f9812fc7e3ba48abe3(_D_bucket_prev_11725, _D_bucket_11724, _G_L_11728, D, _lo_11747, _hi_11748, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _bucket_11744, _delta_11722, _start_11723, _active_11759, _D_reached_11749, _count_11746, _condition_11753, finch_size(_D_bucket_prev_11725, 0), finch_size(_D_bucket_11724, 0), finch_size(_G_L_11728, 1), finch_size(D, 0), finch_size(_active_11759, 0), finch_size(_D_reached_11749, 0))
                            _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                            _count_11746 = glam_release!(_count_11746, glam_args)
                            while _condition_11753[]
                                _condition_11753 = glam_release!(_condition_11753, glam_args)
                                if __active_11759_in_dense_11787[]
                                    __active_11759_in_dense_11787 = glam_release!(__active_11759_in_dense_11787, glam_args)
                                    _active_11759 = glam_release!(_active_11759, glam_args)
                                    _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                                    __active_11759_nnz_11790 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_11759_use_dense_11788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_11759_to_sparse_11789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_to_sparse_11789, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_c71d77ab0dc642d69aed285fd7e19ab5(_D_bucket_prev_11725, _D_bucket_11724, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, __active_11759_nnz_11790, __active_11759_use_dense_11788, __active_11759_to_sparse_11789, finch_size(_D_bucket_prev_11725, 0), finch_size(_active_11759, 0))
                                    __active_11759_nnz_11790 = glam_release!(__active_11759_nnz_11790, glam_args)
                                    if __active_11759_to_sparse_11789[]
                                        __active_11759_to_sparse_11789 = glam_release!(__active_11759_to_sparse_11789, glam_args)
                                        __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                                        __active_11759_alt_11785 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_11759, 0), ))
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_bbe8cc8f0d034897b08cd97c55607c6c(_active_11759, __D_bucket_11724_prev_11760, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_alt_11785, finch_size(_active_11759, 0))
                                    else
                                        __active_11759_to_sparse_11789 = glam_release!(__active_11759_to_sparse_11789, glam_args)
                                    end
                                else
                                    __active_11759_in_dense_11787 = glam_release!(__active_11759_in_dense_11787, glam_args)
                                    __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                                    __active_11759_alt_11785 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_8e1dda45307644acabe57bfcf73cc41c(_D_bucket_prev_11725, _D_bucket_11724, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_alt_11785, finch_size(_D_bucket_prev_11725, 0))
                                    __active_11759_stored_11791 = glam_dimension_size(__active_11759_alt_11785, 0)
                                    __active_11759_use_dense_11788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_69536e9ba36c4ac8ad315c4873569b40(__active_11759_stored_11791, __active_11759_alt_11785, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_use_dense_11788)
                                    __active_11759_stored_11791 = glam_release!(__active_11759_stored_11791, glam_args)
                                    if __active_11759_use_dense_11788[]
                                        _active_11759 = glam_release!(_active_11759, glam_args)
                                        _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11759_alt_11785, 0), ))
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_864a6e4a55c147dfb4afef7dac615d32(__active_11759_alt_11785, __D_bucket_11724_prev_11760, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, finch_size(__active_11759_alt_11785, 0))
                                    end
                                end
                                __active_11759_in_dense_11787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_66d9dee21b394f3da32c407668913440(__active_11759_use_dense_11788, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_dense_11787)
                                if __active_11759_use_dense_11788[]
                                    __active_11759_use_dense_11788 = glam_release!(__active_11759_use_dense_11788, glam_args)
                                    _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_11728, 1), ))
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_prev_11725, _D_reached_11749, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_8d4dd2abd3434be5a644bb72e630fcda(_active_11759, _D_bucket_11724, _D_bucket_prev_11725, _G_L_11728, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_reached_11749, finch_size(_active_11759, 0), finch_size(_G_L_11728, 1))
                                    _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                                else
                                    __active_11759_use_dense_11788 = glam_release!(__active_11759_use_dense_11788, glam_args)
                                    _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_11728, 1), ))
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_prev_11725, _D_reached_11749, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_cd59bb7905b9434292addfa2c1d7f935(__active_11759_alt_11785, _D_bucket_11724, _D_bucket_prev_11725, _G_L_11728, __D_bucket_11724_prev_11760, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_reached_11749, finch_size(__active_11759_alt_11785, 0), finch_size(_G_L_11728, 1))
                                    _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                                end
                                _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_697e256f71194932a1e64bc864f27e21(D, _D_reached_11749, _lo_11747, _hi_11748, _D_bucket_prev_11725, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _start_11723, _D_bucket_11724, _count_11746, _condition_11753, finch_size(D, 0), finch_size(_D_reached_11749, 0), finch_size(_D_bucket_11724, 0))
                                _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                                _count_11746 = glam_release!(_count_11746, glam_args)
                            end
                            _condition_11753 = glam_release!(_condition_11753, glam_args)
                            break
                        end
                        _condition_11753 = glam_release!(_condition_11753, glam_args)
                        __active_11759_in_alt_11792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_alt_11792, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_d91f4d7aaab04969bcda273716a383da(__active_11759_in_dense_11787, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_alt_11792)
                        __active_11759_in_dense_11787 = glam_release!(__active_11759_in_dense_11787, glam_args)
                        _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                        _D_bucket_prev_11725 = glam_release!(_D_bucket_prev_11725, glam_args)
                        if __active_11759_in_alt_11792[]
                            __active_11759_in_alt_11792 = glam_release!(__active_11759_in_alt_11792, glam_args)
                            _active_11759 = glam_release!(_active_11759, glam_args)
                            _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11759_alt_11785, 0), ))
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_d5ed6e4c5f344eae9ba8a363defeb65c(__active_11759_alt_11785, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, finch_size(__active_11759_alt_11785, 0))
                            __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                        else
                            __active_11759_in_alt_11792 = glam_release!(__active_11759_in_alt_11792, glam_args)
                            __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                        end
                        break
                    end
                    _condition_11753 = glam_release!(_condition_11753, glam_args)
                    _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                    _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_11761 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_11751 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_11745 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_11754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11754, _delta_11722, _start_11723, D, ) = kernel_e54d791444ec435b8c24ec7f502b6ff2(D, _lo_11747, _hi_11748, __D_bucket_11724_prev_11760, _G_H_11731, _bucket_11744, _start_11723, _delta_11722, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_L_11728, _active_11759, _D_bucket_11724, _active_11761, _D_reached_heavy_11751, _remaining_11745, _condition_11754, finch_size(D, 0), finch_size(__D_bucket_11724_prev_11760, 0), finch_size(_G_H_11731, 1), finch_size(_active_11761, 0), finch_size(_D_reached_heavy_11751, 0))
                    _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                    _D_reached_heavy_11751 = glam_release!(_D_reached_heavy_11751, glam_args)
                    _hi_11748 = glam_release!(_hi_11748, glam_args)
                    _lo_11747 = glam_release!(_lo_11747, glam_args)
                    _remaining_11745 = glam_release!(_remaining_11745, glam_args)
                    while _condition_11754[]
                        _condition_11754 = glam_release!(_condition_11754, glam_args)
                        _lo_11747 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_11748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_dca08ee2d51c4ca4b759c77e8eff1980(_start_11723, _bucket_11744, _delta_11722, D, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _lo_11747, _hi_11748, _D_bucket_11724, _count_11746, _condition_11753, finch_size(D, 0), finch_size(_D_bucket_11724, 0))
                        _count_11746 = glam_release!(_count_11746, glam_args)
                        while _condition_11753[]
                            _condition_11753 = glam_release!(_condition_11753, glam_args)
                            _D_bucket_prev_11725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_11724, 0), ))
                            _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_11724, 0), ))
                            _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_11786 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_11725, _D_bucket_11724 = _D_bucket_11724, _D_bucket_prev_11725
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _init_arg_11786, _lo_11747, _start_11723, D, ) = kernel_5a950ef395ac463f90d730e2a8e7111d(_D_bucket_11724, _G_L_11728, D, _lo_11747, _hi_11748, _active_11759, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _active_11761, _bucket_11744, _delta_11722, _start_11723, _D_bucket_prev_11725, _D_reached_11749, _count_11746, _condition_11753, _init_arg_11786, finch_size(_D_bucket_11724, 0), finch_size(_G_L_11728, 1), finch_size(D, 0), finch_size(_D_bucket_prev_11725, 0), finch_size(_D_reached_11749, 0))
                            _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                            _count_11746 = glam_release!(_count_11746, glam_args)
                            __active_11759_alt_11785 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11786[]))), Int(_init_arg_11786[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11786[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_11786 = glam_release!(_init_arg_11786, glam_args)
                            __active_11759_in_dense_11787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_54fadd4eab494012bbd476596cad4a5b(__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_dense_11787)
                            while _condition_11753[]
                                _condition_11753 = glam_release!(_condition_11753, glam_args)
                                _active_11759 = glam_release!(_active_11759, glam_args)
                                _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                                _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                                _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_d787ed4a9c8642a29eb95af7cb09f0b1(_D_bucket_prev_11725, _D_bucket_11724, _G_L_11728, D, _lo_11747, _hi_11748, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _active_11761, _bucket_11744, _delta_11722, _start_11723, _active_11759, _D_reached_11749, _count_11746, _condition_11753, finch_size(_D_bucket_prev_11725, 0), finch_size(_D_bucket_11724, 0), finch_size(_G_L_11728, 1), finch_size(D, 0), finch_size(_active_11759, 0), finch_size(_D_reached_11749, 0))
                                _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                                _count_11746 = glam_release!(_count_11746, glam_args)
                                while _condition_11753[]
                                    _condition_11753 = glam_release!(_condition_11753, glam_args)
                                    if __active_11759_in_dense_11787[]
                                        __active_11759_in_dense_11787 = glam_release!(__active_11759_in_dense_11787, glam_args)
                                        _active_11759 = glam_release!(_active_11759, glam_args)
                                        _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_11725, 0), ))
                                        __active_11759_nnz_11790 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_11759_use_dense_11788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_11759_to_sparse_11789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_to_sparse_11789, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_6cd1a9ab2598432db9c74aa4adff29c2(_D_bucket_prev_11725, _D_bucket_11724, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, __active_11759_nnz_11790, __active_11759_use_dense_11788, __active_11759_to_sparse_11789, finch_size(_D_bucket_prev_11725, 0), finch_size(_active_11759, 0))
                                        __active_11759_nnz_11790 = glam_release!(__active_11759_nnz_11790, glam_args)
                                        if __active_11759_to_sparse_11789[]
                                            __active_11759_to_sparse_11789 = glam_release!(__active_11759_to_sparse_11789, glam_args)
                                            __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                                            __active_11759_alt_11785 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_11759, 0), ))
                                            (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_4939e54dc4744157bbef7acac3c34ec5(_active_11759, __D_bucket_11724_prev_11760, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_alt_11785, finch_size(_active_11759, 0))
                                        else
                                            __active_11759_to_sparse_11789 = glam_release!(__active_11759_to_sparse_11789, glam_args)
                                        end
                                    else
                                        __active_11759_in_dense_11787 = glam_release!(__active_11759_in_dense_11787, glam_args)
                                        __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                                        __active_11759_alt_11785 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_11725, 0), ))
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_2b0ada7f5a8440e38de379b1bf4b9e4c(_D_bucket_prev_11725, _D_bucket_11724, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_alt_11785, finch_size(_D_bucket_prev_11725, 0))
                                        __active_11759_stored_11791 = glam_dimension_size(__active_11759_alt_11785, 0)
                                        __active_11759_use_dense_11788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_2290f9fef6a046f8a1522ef3d4d6cdd6(__active_11759_stored_11791, __active_11759_alt_11785, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_use_dense_11788)
                                        __active_11759_stored_11791 = glam_release!(__active_11759_stored_11791, glam_args)
                                        if __active_11759_use_dense_11788[]
                                            _active_11759 = glam_release!(_active_11759, glam_args)
                                            _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11759_alt_11785, 0), ))
                                            (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_7f318e29feb7465283654035a23c5104(__active_11759_alt_11785, __D_bucket_11724_prev_11760, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, finch_size(__active_11759_alt_11785, 0))
                                        end
                                    end
                                    __active_11759_in_dense_11787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11759_use_dense_11788, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_9b24970728ad46eba8c18b730f563b3d(__active_11759_use_dense_11788, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_dense_11787)
                                    if __active_11759_use_dense_11788[]
                                        __active_11759_use_dense_11788 = glam_release!(__active_11759_use_dense_11788, glam_args)
                                        _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_11728, 1), ))
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_prev_11725, _D_reached_11749, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_f26fbf8ac4ba46f0ac44b6dd890743db(_active_11759, _D_bucket_11724, _D_bucket_prev_11725, _G_L_11728, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_reached_11749, finch_size(_active_11759, 0), finch_size(_G_L_11728, 1))
                                        _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                                    else
                                        __active_11759_use_dense_11788 = glam_release!(__active_11759_use_dense_11788, glam_args)
                                        _D_reached_11749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_11728, 1), ))
                                        (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_prev_11725, _D_reached_11749, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_b49046626e6e4608960fc470c8de0871(__active_11759_alt_11785, _D_bucket_11724, _D_bucket_prev_11725, _G_L_11728, __D_bucket_11724_prev_11760, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _D_reached_11749, finch_size(__active_11759_alt_11785, 0), finch_size(_G_L_11728, 1))
                                        _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                                    end
                                    _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_11746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_11753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _D_bucket_prev_11725, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11753, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_8db52da5ca8a4022a77e7bbbb530f688(D, _D_reached_11749, _lo_11747, _hi_11748, _D_bucket_prev_11725, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_dense_11787, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, _D_bucket_11724, _count_11746, _condition_11753, finch_size(D, 0), finch_size(_D_reached_11749, 0), finch_size(_D_bucket_11724, 0))
                                    _D_reached_11749 = glam_release!(_D_reached_11749, glam_args)
                                    _count_11746 = glam_release!(_count_11746, glam_args)
                                end
                                _condition_11753 = glam_release!(_condition_11753, glam_args)
                                break
                            end
                            _condition_11753 = glam_release!(_condition_11753, glam_args)
                            __active_11759_in_alt_11792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11759_in_alt_11792, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_6a9add2229094d9496d11406b4faef3a(__active_11759_in_dense_11787, __D_bucket_11724_prev_11760, __active_11759_alt_11785, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, __active_11759_in_alt_11792)
                            __active_11759_in_dense_11787 = glam_release!(__active_11759_in_dense_11787, glam_args)
                            _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                            _D_bucket_prev_11725 = glam_release!(_D_bucket_prev_11725, glam_args)
                            if __active_11759_in_alt_11792[]
                                __active_11759_in_alt_11792 = glam_release!(__active_11759_in_alt_11792, glam_args)
                                _active_11759 = glam_release!(_active_11759, glam_args)
                                _active_11759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11759_alt_11785, 0), ))
                                (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, ) = kernel_08b9fd5a090a479da1bbfdd61a497568(__active_11759_alt_11785, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11761, _bucket_11744, _delta_11722, _hi_11748, _lo_11747, _start_11723, D, _active_11759, finch_size(__active_11759_alt_11785, 0))
                                __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                            else
                                __active_11759_in_alt_11792 = glam_release!(__active_11759_in_alt_11792, glam_args)
                                __active_11759_alt_11785 = glam_release!(__active_11759_alt_11785, glam_args)
                            end
                            break
                        end
                        _condition_11753 = glam_release!(_condition_11753, glam_args)
                        _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                        _D_bucket_11724 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_d1a47801c9a348c190237ac5e86f52c8(D, _lo_11747, _hi_11748, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, _D_bucket_11724, finch_size(D, 0))
                        _hi_11748 = glam_release!(_hi_11748, glam_args)
                        _lo_11747 = glam_release!(_lo_11747, glam_args)
                        if __active_11761_in_dense_11795[]
                            __active_11761_in_dense_11795 = glam_release!(__active_11761_in_dense_11795, glam_args)
                            _active_11761 = glam_release!(_active_11761, glam_args)
                            _active_11761 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_11724_prev_11760, 0), ))
                            __active_11761_nnz_11798 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_11761_use_dense_11796 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_11761_to_sparse_11797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_to_sparse_11797, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_bcbd963a05c94b23a24e9ebc22fd5f99(__D_bucket_11724_prev_11760, _D_bucket_11724, __active_11761_alt_11793, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _start_11723, D, _active_11761, __active_11761_nnz_11798, __active_11761_use_dense_11796, __active_11761_to_sparse_11797, finch_size(__D_bucket_11724_prev_11760, 0), finch_size(_active_11761, 0))
                            __active_11761_nnz_11798 = glam_release!(__active_11761_nnz_11798, glam_args)
                            if __active_11761_to_sparse_11797[]
                                __active_11761_to_sparse_11797 = glam_release!(__active_11761_to_sparse_11797, glam_args)
                                __active_11761_alt_11793 = glam_release!(__active_11761_alt_11793, glam_args)
                                __active_11761_alt_11793 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_11761, 0), ))
                                (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_b575c5e1b6f546d48b4408541616bf93(_active_11761, __D_bucket_11724_prev_11760, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _start_11723, D, __active_11761_alt_11793, finch_size(_active_11761, 0))
                            else
                                __active_11761_to_sparse_11797 = glam_release!(__active_11761_to_sparse_11797, glam_args)
                            end
                        else
                            __active_11761_in_dense_11795 = glam_release!(__active_11761_in_dense_11795, glam_args)
                            __active_11761_alt_11793 = glam_release!(__active_11761_alt_11793, glam_args)
                            __active_11761_alt_11793 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_11724_prev_11760, 0), ))
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_58f48b0c81c548219cbed893a0b98c75(__D_bucket_11724_prev_11760, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, __active_11761_alt_11793, finch_size(__D_bucket_11724_prev_11760, 0))
                            __active_11761_stored_11799 = glam_dimension_size(__active_11761_alt_11793, 0)
                            __active_11761_use_dense_11796 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_765b494ebc434849b7f66553b1ecaec6(__active_11761_stored_11799, __active_11761_alt_11793, __D_bucket_11724_prev_11760, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, __active_11761_use_dense_11796)
                            __active_11761_stored_11799 = glam_release!(__active_11761_stored_11799, glam_args)
                            if __active_11761_use_dense_11796[]
                                _active_11761 = glam_release!(_active_11761, glam_args)
                                _active_11761 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11761_alt_11793, 0), ))
                                (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_ac2d2f6a70ee49a891f61759fca25420(__active_11761_alt_11793, __D_bucket_11724_prev_11760, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _start_11723, D, _active_11761, finch_size(__active_11761_alt_11793, 0))
                            end
                        end
                        __active_11761_in_dense_11795 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, __active_11761_use_dense_11796, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_bf2ef4aebab74e3f86613d19a342fb3d(__active_11761_use_dense_11796, __D_bucket_11724_prev_11760, __active_11761_alt_11793, _D_bucket_11724, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, __active_11761_in_dense_11795)
                        if __active_11761_use_dense_11796[]
                            __active_11761_use_dense_11796 = glam_release!(__active_11761_use_dense_11796, glam_args)
                            _D_reached_heavy_11751 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_11731, 1), ))
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_reached_heavy_11751, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_eddc54663e3b4f888ce93638b4cc884b(_active_11761, _D_bucket_11724, __D_bucket_11724_prev_11760, _G_H_11731, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_L_11728, _active_11759, _bucket_11744, _delta_11722, _start_11723, D, _D_reached_heavy_11751, finch_size(_active_11761, 0), finch_size(_G_H_11731, 1))
                            _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                        else
                            __active_11761_use_dense_11796 = glam_release!(__active_11761_use_dense_11796, glam_args)
                            _D_reached_heavy_11751 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_11731, 1), ))
                            (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _D_reached_heavy_11751, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, ) = kernel_97534e0fec634ee98de120e6b8dbb5e2(__active_11761_alt_11793, _D_bucket_11724, __D_bucket_11724_prev_11760, _G_H_11731, __active_11761_in_dense_11795, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _delta_11722, _start_11723, D, _D_reached_heavy_11751, finch_size(__active_11761_alt_11793, 0), finch_size(_G_H_11731, 1))
                            _D_bucket_11724 = glam_release!(_D_bucket_11724, glam_args)
                        end
                        _remaining_11745 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_11754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _bucket_11744, _condition_11754, _delta_11722, _start_11723, D, ) = kernel_213688eb4ee147e48bfcb78154fc626c(D, _D_reached_heavy_11751, _bucket_11744, _start_11723, _delta_11722, __D_bucket_11724_prev_11760, __active_11761_alt_11793, __active_11761_in_dense_11795, _G_H_11731, _G_L_11728, _active_11759, _active_11761, _remaining_11745, _condition_11754, finch_size(D, 0), finch_size(_D_reached_heavy_11751, 0))
                        _D_reached_heavy_11751 = glam_release!(_D_reached_heavy_11751, glam_args)
                        _remaining_11745 = glam_release!(_remaining_11745, glam_args)
                    end
                    _condition_11754 = glam_release!(_condition_11754, glam_args)
                    break
                end
                _condition_11754 = glam_release!(_condition_11754, glam_args)
                __active_11761_in_alt_11800 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_11761_in_alt_11800, D, ) = kernel_640670002f764f0d88f084dd3c6f61a8(__active_11761_in_dense_11795, D, __active_11761_in_alt_11800)
                __D_bucket_11724_prev_11760 = glam_release!(__D_bucket_11724_prev_11760, glam_args)
                __active_11761_alt_11793 = glam_release!(__active_11761_alt_11793, glam_args)
                __active_11761_in_dense_11795 = glam_release!(__active_11761_in_dense_11795, glam_args)
                _G_H_11731 = glam_release!(_G_H_11731, glam_args)
                _G_L_11728 = glam_release!(_G_L_11728, glam_args)
                _active_11759 = glam_release!(_active_11759, glam_args)
                _active_11761 = glam_release!(_active_11761, glam_args)
                _bucket_11744 = glam_release!(_bucket_11744, glam_args)
                _delta_11722 = glam_release!(_delta_11722, glam_args)
                _start_11723 = glam_release!(_start_11723, glam_args)
                if __active_11761_in_alt_11800[]
                    __active_11761_in_alt_11800 = glam_release!(__active_11761_in_alt_11800, glam_args)
                else
                    __active_11761_in_alt_11800 = glam_release!(__active_11761_in_alt_11800, glam_args)
                end
                break
            end
            _condition_11754 = glam_release!(_condition_11754, glam_args)
            _G_H_11731 = glam_release!(_G_H_11731, glam_args)
            _G_L_11728 = glam_release!(_G_L_11728, glam_args)
            _bucket_11744 = glam_release!(_bucket_11744, glam_args)
            _delta_11722 = glam_release!(_delta_11722, glam_args)
            _start_11723 = glam_release!(_start_11723, glam_args)
        end
    else
        _condition_11757 = glam_release!(_condition_11757, glam_args)
        _changed_11823 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_11823, D, G, ) = kernel_2144af2edd3a4a32bc16e678cee58309(D, G, _changed_11823)
        while _changed_11823[]
            _changed_11823 = glam_release!(_changed_11823, glam_args)
            _D_prev_11762 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_11768 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_11762, _init_arg_11768, D, G, ) = kernel_bf11fb0b197d4bbb9426de3923aa4157(D, G, _D_prev_11762, _init_arg_11768, finch_size(D, 0))
            _active_11763 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11768[]))), Int(_init_arg_11768[])))
            _init_arg_11768 = glam_release!(_init_arg_11768, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_11802 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_11762, _init_arg_11802, D, G, ) = kernel_c42b31bc29554a7780ab9eb219fe8a98(D, G, _active_11763, _D_prev_11762, D_new, _init_arg_11802, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_11763 = glam_release!(_active_11763, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_11763_alt_11801 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11802[]))), Int(_init_arg_11802[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11802[])), Finch.PlusOneVector(Int64[])))
            _init_arg_11802 = glam_release!(_init_arg_11802, glam_args)
            __active_11763_in_dense_11803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_11816 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_11763_alt_11801, __active_11763_in_dense_11803, _D_prev_11762, _changed_11816, D, G, ) = kernel_0d8386fe47bd4d228a74e66fa861a0cf(__active_11763_alt_11801, _D_prev_11762, D, G, __active_11763_in_dense_11803, _changed_11816)
            while _changed_11816[]
                _changed_11816 = glam_release!(_changed_11816, glam_args)
                _active_11763 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_11762, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_11762, 0), ))
                _changed_11809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_11763_alt_11801, __active_11763_in_dense_11803, _D_prev_11762, _active_11763, _changed_11809, D, G, ) = kernel_439a41720e4e40aa8bf59a6e8f3f3de2(_D_prev_11762, D, G, __active_11763_alt_11801, __active_11763_in_dense_11803, _active_11763, D_new, _changed_11809, finch_size(_D_prev_11762, 0), finch_size(G, 1), finch_size(_active_11763, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                while _changed_11809[]
                    _changed_11809 = glam_release!(_changed_11809, glam_args)
                    __D_prev_11762_prev_11810 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_11762, 0), ))
                    (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_in_dense_11803, _D_prev_11762, _active_11763, D, G, ) = kernel_df6e25c09af14338867432cd609fae13(_D_prev_11762, __active_11763_alt_11801, __active_11763_in_dense_11803, _active_11763, D, G, __D_prev_11762_prev_11810, finch_size(_D_prev_11762, 0))
                    if __active_11763_in_dense_11803[]
                        __active_11763_in_dense_11803 = glam_release!(__active_11763_in_dense_11803, glam_args)
                        _active_11763 = glam_release!(_active_11763, glam_args)
                        _active_11763 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_11762, 0), ))
                        __active_11763_nnz_11806 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_11763_use_dense_11804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_11763_to_sparse_11805 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_to_sparse_11805, __active_11763_use_dense_11804, _D_prev_11762, _active_11763, D, G, ) = kernel_1a886a69a1344f42940aa291dd6b1821(_D_prev_11762, D, __D_prev_11762_prev_11810, __active_11763_alt_11801, G, _active_11763, __active_11763_nnz_11806, __active_11763_use_dense_11804, __active_11763_to_sparse_11805, finch_size(_D_prev_11762, 0), finch_size(_active_11763, 0))
                        __active_11763_nnz_11806 = glam_release!(__active_11763_nnz_11806, glam_args)
                        if __active_11763_to_sparse_11805[]
                            __active_11763_to_sparse_11805 = glam_release!(__active_11763_to_sparse_11805, glam_args)
                            __active_11763_alt_11801 = glam_release!(__active_11763_alt_11801, glam_args)
                            __active_11763_alt_11801 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_11763, 0), ))
                            (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_use_dense_11804, _D_prev_11762, _active_11763, D, G, ) = kernel_8cd8ae4c49104d298ea07ada34bfb26d(_active_11763, __D_prev_11762_prev_11810, __active_11763_use_dense_11804, _D_prev_11762, D, G, __active_11763_alt_11801, finch_size(_active_11763, 0))
                        else
                            __active_11763_to_sparse_11805 = glam_release!(__active_11763_to_sparse_11805, glam_args)
                        end
                    else
                        __active_11763_in_dense_11803 = glam_release!(__active_11763_in_dense_11803, glam_args)
                        __active_11763_alt_11801 = glam_release!(__active_11763_alt_11801, glam_args)
                        __active_11763_alt_11801 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_11762, 0), ))
                        (__D_prev_11762_prev_11810, __active_11763_alt_11801, _D_prev_11762, _active_11763, D, G, ) = kernel_ed7e6e822e5a43db93405a85775519ac(_D_prev_11762, D, __D_prev_11762_prev_11810, _active_11763, G, __active_11763_alt_11801, finch_size(_D_prev_11762, 0))
                        __active_11763_stored_11807 = glam_dimension_size(__active_11763_alt_11801, 0)
                        __active_11763_use_dense_11804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_use_dense_11804, _D_prev_11762, _active_11763, D, G, ) = kernel_255e154834144059aa6974f1d8f5c8e3(__active_11763_stored_11807, __active_11763_alt_11801, __D_prev_11762_prev_11810, _D_prev_11762, _active_11763, D, G, __active_11763_use_dense_11804)
                        __active_11763_stored_11807 = glam_release!(__active_11763_stored_11807, glam_args)
                        if __active_11763_use_dense_11804[]
                            _active_11763 = glam_release!(_active_11763, glam_args)
                            _active_11763 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_11763_alt_11801, 0), ))
                            (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_use_dense_11804, _D_prev_11762, _active_11763, D, G, ) = kernel_253c47931fdd43ad9b594e5b6f0c69f1(__active_11763_alt_11801, __D_prev_11762_prev_11810, __active_11763_use_dense_11804, _D_prev_11762, D, G, _active_11763, finch_size(__active_11763_alt_11801, 0))
                        end
                    end
                    __active_11763_in_dense_11803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_in_dense_11803, __active_11763_use_dense_11804, _D_prev_11762, _active_11763, D, G, ) = kernel_7991a27d6e1944dbafe14db382d30ffa(__active_11763_use_dense_11804, __D_prev_11762_prev_11810, __active_11763_alt_11801, _D_prev_11762, _active_11763, D, G, __active_11763_in_dense_11803)
                    if __active_11763_use_dense_11804[]
                        __active_11763_use_dense_11804 = glam_release!(__active_11763_use_dense_11804, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_in_dense_11803, _D_prev_11762, _active_11763, D, D_new, G, ) = kernel_5d59a438d08744b9ab4f6819a3fd6428(_active_11763, D, _D_prev_11762, G, __D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_in_dense_11803, D_new, finch_size(_active_11763, 0), finch_size(G, 1))
                    else
                        __active_11763_use_dense_11804 = glam_release!(__active_11763_use_dense_11804, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_in_dense_11803, _D_prev_11762, _active_11763, D, D_new, G, ) = kernel_c65b293ffd814e21adf160498583f4cc(__active_11763_alt_11801, D, _D_prev_11762, G, __D_prev_11762_prev_11810, __active_11763_in_dense_11803, _active_11763, D_new, finch_size(__active_11763_alt_11801, 0), finch_size(G, 1))
                    end
                    __D_prev_11762_changed_11812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_11815 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_11809 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_11763_alt_11801, __active_11763_in_dense_11803, _D_prev_11762, _active_11763, _changed_11809, D, G, ) = kernel_30db14f5a60a44c58011fe51e5420b8b(D, D_new, _D_prev_11762, __D_prev_11762_prev_11810, __active_11763_alt_11801, __active_11763_in_dense_11803, _active_11763, G, __D_prev_11762_changed_11812, _D_changed_11815, _changed_11809, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_11762, 0))
                    __D_prev_11762_changed_11812 = glam_release!(__D_prev_11762_changed_11812, glam_args)
                    __D_prev_11762_prev_11810 = glam_release!(__D_prev_11762_prev_11810, glam_args)
                    _D_changed_11815 = glam_release!(_D_changed_11815, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_11809 = glam_release!(_changed_11809, glam_args)
                break
            end
            _changed_11816 = glam_release!(_changed_11816, glam_args)
            __active_11763_in_alt_11808 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_11763_in_alt_11808, D, ) = kernel_640670002f764f0d88f084dd3c6f61a8(__active_11763_in_dense_11803, D, __active_11763_in_alt_11808)
            __active_11763_alt_11801 = glam_release!(__active_11763_alt_11801, glam_args)
            __active_11763_in_dense_11803 = glam_release!(__active_11763_in_dense_11803, glam_args)
            _D_prev_11762 = glam_release!(_D_prev_11762, glam_args)
            _active_11763 = glam_release!(_active_11763, glam_args)
            if __active_11763_in_alt_11808[]
                __active_11763_in_alt_11808 = glam_release!(__active_11763_in_alt_11808, glam_args)
            else
                __active_11763_in_alt_11808 = glam_release!(__active_11763_in_alt_11808, glam_args)
            end
            break
        end
        _changed_11823 = glam_release!(_changed_11823, glam_args)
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
