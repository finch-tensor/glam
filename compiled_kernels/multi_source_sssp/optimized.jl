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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#772 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#773, D, G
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
    Finch.@finch_kernel function kernel_51bd60f93de545cd84a48673c4256630(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#745 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#756 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#771 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#771, #delta#740, #start#741, D, G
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
    Finch.@finch_kernel function kernel_53cccbfcebef47f89edf98fa4242846b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#757, #condition#763, #delta#740, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7ef6a2358abc4dc0a83971805bb93391(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#763 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#826 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#827 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#757, #condition#763, #delta#740, #init_arg#826, #init_arg#827, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4be6329fac5e448f9be187e295d21503(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v7,v4,v5,v0
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#763 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#808_staged#970 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#808, #bucket#757, #condition#763, #delta#740, #start#741, D, G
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
    Finch.@finch_kernel function kernel_fd66828607e84138885d36ca26910676(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v14,v15)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#763 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #condition#763, #delta#740, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_d5eb3caad0514214b7300f0620af8142(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        for v17 = 1:v9
            for v18 = 1:v10
                if !isequal(!isequal(v0[v18,v17],Inf),false)
                    v8[v18,v17] <<Finch.initwrite(false)>>= !isequal(v0[v18,v17],Inf)
                end
            end
        end
        return v1,v8,v2,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 6
# arguments: #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#762 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#742, #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #condition#762, #delta#740, #hi#761, #lo#760, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_9acc243d1a2846848eb28fd6bccd39ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v22)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v23 = 1:v13
            for v24 = 1:v14
                if !isequal(ifelse(Finch.and((v3[v24,v23] >= v8[]),(v3[v24,v23] < v9[])),v3[v24,v23],Inf),Inf)
                    v10[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v24,v23] >= v8[]),(v3[v24,v23] < v9[])),v3[v24,v23],Inf)
                end
            end
        end
        v11 .= 0
        for v25 = 1:v21
            for v26 = 1:v22
                v11[] += !isequal(v10[v26,v25],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v10,v4,v5,v6,v1,v12,v2,v9,v8,v0,v3,v7
    end
end)

# block kernel 7
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#812 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#774, #D_frontier#742, #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #delta#740, #hi#761, #lo#760, #push_pull_condition#812, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_354ebab49f974603acab0162125b6a52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v11 .= Inf
        for v27 = 1:v15
            for v28 = 1:v16
                if !isequal(v0[v28,v27],Inf)
                    v11[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
                end
            end
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= (finch_size(v0,0) * finch_size(v1,0))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((finch_size(v0,0) * min(finch_size(v0,1),finch_size(v2,0))) * (v3[] / max(min(finch_size(v0,1),finch_size(v2,0)),1)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v11,v0,v1,v4,v3,v5,v6,v7,v8,v14,v9,v10,v2
    end
end)

# block kernel 8
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1141 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#742_prev#774, #D_reached#743, #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #delta#740, #hi#761, #lo#760, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_3978280551e942a092cb1546303456c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= Inf
        for v28 = 1:v14
            for v29 = 1:v16
                v13 .= Inf
                for v30 = 1:v15
                    v13[] <<min>>= (v0[Finch.follow(v30),v28] + v1[v30,v29])
                end
                if !isequal(v13[],Inf)
                    v12[v29,v28] <<min>>= v13[]
                end
            end
        end
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 9
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#742_prev#774, #D_reached#743, #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #delta#740, #hi#761, #lo#760, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d692c56d6cd241b89cb33cc97a326354(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    for v29 = 1:v16
                        if !isequal((v0[v28,v27] + v1[v29,v28]),Inf)
                            v12[v29,v27] <<min>>= (v0[v28,v27] + v1[v29,v28])
                        end
                    end
                end
            end
        end
        return v2,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 10
# arguments: #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#762 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#774, #D_frontier#742, #D_reached#743, #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #condition#762, #delta#740, #hi#761, #lo#760, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_6a776e721c2e4de3b9c68f977791987e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v12 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                if !isequal(ifelse(Finch.and(Finch.and((v0[v30,v29] >= v1[]),(v0[v30,v29] < v2[])),!isequal(min(v0[v30,v29],v3[v30,v29]),v3[v30,v29])),v0[v30,v29],Inf),Inf)
                    v12[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v30,v29] >= v1[]),(v0[v30,v29] < v2[])),!isequal(min(v0[v30,v29],v3[v30,v29]),v3[v30,v29])),v0[v30,v29],Inf)
                end
            end
        end
        for v31 = 1:v15
            for v32 = 1:v16
                v3[v32,v31] <<min>>= v0[v32,v31]
            end
        end
        v13 .= 0
        for v33 = 1:v27
            for v34 = 1:v28
                v13[] += !isequal(v12[v34,v33],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v12,v0,v5,v6,v7,v8,v14,v9,v2,v1,v10,v3,v11
    end
end)

# block kernel 11
# arguments: ##D_frontier#742_prev#774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#775 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#785 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#743_new#782 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#743_merged#783 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#762 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#774, #D_frontier#742, #D_reached#743, #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #condition#762, #delta#740, #hi#761, #lo#760, #start#741, D, G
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
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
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
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_23deaf39268e455197314a9dcf2490b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v33,v34,v35,v36,v39,v40)
        v13 .= false
        for v41 = 1:v19
            for v42 = 1:v20
                if !isequal(!isequal(v0[v42,v41],v1[v42,v41]),false)
                    v13[v42,v41] <<Finch.initwrite(false)>>= !isequal(v0[v42,v41],v1[v42,v41])
                end
            end
        end
        for v43 = 1:v33
            for v44 = 1:v34
                if v13[v44,v43]
                    v0[v44,v43] := v1[v44,v43]
                end
            end
        end
        v14 .= false
        for v45 = 1:v33
            for v46 = 1:v34
                if !isequal(v13[v46,v45],false)
                    for v47 = 1:v24
                        if !isequal(Finch.and(v13[v46,v45],v2[v47,v46]),false)
                            v14[v47,v45] |= Finch.and(v13[v46,v45],v2[v47,v46])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v48 = 1:v35
            for v49 = 1:v22
                if !isequal(v1[v49,v48],Inf)
                    for v50 = 1:v36
                        if !isequal((ifelse(v14[Finch.follow(v50),v48],0,Inf) + v1[v49,v48] + v3[v50,v49]),Inf)
                            v15[v50,v48] <<min>>= (ifelse(v14[Finch.follow(v50),v48],0,Inf) + v1[v49,v48] + v3[v50,v49])
                        end
                    end
                end
            end
        end
        v16 .= Inf
        for v51 = 1:v35
            for v52 = 1:v36
                if !isequal(ifelse(v14[v52,v51],v15[v52,v51],v4[v52,v51]),Inf)
                    v16[v52,v51] <<Finch.initwrite(Inf)>>= ifelse(v14[v52,v51],v15[v52,v51],v4[v52,v51])
                end
            end
        end
        v1 .= Inf
        for v53 = 1:v39
            for v54 = 1:v40
                if !isequal(ifelse(Finch.and(Finch.and((v16[v54,v53] >= v5[]),(v16[v54,v53] < v6[])),!isequal(min(v16[v54,v53],v7[v54,v53]),v7[v54,v53])),v16[v54,v53],Inf),Inf)
                    v1[v54,v53] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v54,v53] >= v5[]),(v16[v54,v53] < v6[])),!isequal(min(v16[v54,v53],v7[v54,v53]),v7[v54,v53])),v16[v54,v53],Inf)
                end
            end
        end
        for v55 = 1:v39
            for v56 = 1:v40
                v7[v56,v55] <<min>>= v16[v56,v55]
            end
        end
        v17 .= 0
        for v57 = 1:v21
            for v58 = 1:v22
                v17[] += !isequal(v1[v58,v57],Inf)
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v0,v1,v16,v8,v2,v9,v10,v18,v11,v6,v5,v12,v7,v3
    end
end)

# block kernel 12
# arguments: #bucket#757 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#808 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#809 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#808, #G_nonfill#784, #G_stored#809, #bucket#757, #condition#763, #delta#740, #start#741, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_b49a6fe4011544b184db2e3a7f3163dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v0[] += 1
        v8 .= 0
        for v18 = 1:v10
            for v19 = 1:v11
                v8[] += Finch.and((v1[v19,v18] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v19,v18],Inf))
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 13
# arguments: #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#765 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#753, #G_L#750, #bucket#764, #condition#770, #delta#740, #start#741, D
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
    Finch.@finch_kernel function kernel_2daf001c935b40708d176575f3c2ac7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 14
# arguments: #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#742, #G_H#753, #G_L#750, #bucket#764, #condition#769, #delta#740, #hi#768, #lo#767, #start#741, D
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
    Finch.@finch_kernel function kernel_b6c784be950644c181f005d0055e90ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 15
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#769 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#750_nonfill#800 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#742_prev#776, ##G_L#750_nonfill#800, #D_frontier#742, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#769, #delta#740, #hi#768, #lo#767, #start#741, D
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
    Finch.@finch_kernel function kernel_fbe3ba0a20814288ba3aecd077fc2e43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v23,v24,v25)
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

# block kernel 16
# arguments: ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_nonfill#800 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#777 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#801 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#743_new#798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#743_merged#799 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#776, ##G_L#750_nonfill#800, #D_frontier#742, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#769, #delta#740, #hi#768, #lo#767, #start#741, D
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
    Finch.@finch_kernel function kernel_b3fc42b9f37c4dba8b75bdda72903758(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v32,v33,v34,v35,v38,v39)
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

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#765 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#778, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#770, #delta#740, #start#741, D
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
    Finch.@finch_kernel function kernel_e860f4955de048cd9460c21a77419218(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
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

# block kernel 18
# arguments: #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#770 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#829 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#830 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#742_prev#778, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#770, #delta#740, #init_arg#829, #init_arg#830, #start#741, D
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
    Finch.@finch_kernel function kernel_4f97ebb8e3184bd9bfba37e76e06841e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v6,v9,v10,v7,v8
    end
end)

# block kernel 19
# arguments: #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#770 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#750_T#813_staged#1596 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#742_prev#778, ##G_L#750_T#813, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#770, #delta#740, #start#741, D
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
    Finch.@finch_kernel function kernel_390a799cebf1434da207edcb3b7c98d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v24)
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

# block kernel 20
# arguments: #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#770 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#770, #delta#740, #start#741, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_ce6ee2f8dc3d4b9194917ae411c91405(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v11 .= false
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(!isequal(v0[v30,v29],Inf),false)
                    v11[v30,v29] <<Finch.initwrite(false)>>= !isequal(v0[v30,v29],Inf)
                end
            end
        end
        v12 .= false
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(!isequal(v1[v32,v31],Inf),false)
                    v12[v32,v31] <<Finch.initwrite(false)>>= !isequal(v1[v32,v31],Inf)
                end
            end
        end
        return v2,v11,v3,v12,v4,v5,v0,v1,v6,v7,v8,v9,v10
    end
end)

# block kernel 21
# arguments: #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_frontier#742, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#769, #delta#740, #hi#768, #lo#767, #start#741, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_151531aa2b3447e08a82457aa1da1a3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v33,v34)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                if !isequal(ifelse(Finch.and((v3[v36,v35] >= v12[]),(v3[v36,v35] < v13[])),v3[v36,v35],Inf),Inf)
                    v14[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v36,v35] >= v12[]),(v3[v36,v35] < v13[])),v3[v36,v35],Inf)
                end
            end
        end
        v15 .= 0
        for v37 = 1:v33
            for v38 = 1:v34
                v15[] += !isequal(v14[v38,v37],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v7,v8,v14,v9,v10,v11,v1,v16,v2,v13,v12,v0,v3
    end
end)

# block kernel 22
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#815 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#776, ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_frontier#742, #G_H#753, #G_L#750, #bucket#764, #delta#740, #hi#768, #lo#767, #push_pull_condition#817, #start#741, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d6053d3df7044ed2ab7340077858ff97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                if !isequal(v0[v37,v36],Inf)
                    v14[v37,v36] <<Finch.initwrite(Inf)>>= v0[v37,v36]
                end
            end
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= (finch_size(v0,0) * finch_size(v1,0))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((finch_size(v0,0) * min(finch_size(v0,1),finch_size(v2,0))) * (v3[] / max(min(finch_size(v0,1),finch_size(v2,0)),1)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v14,v4,v5,v1,v6,v3,v0,v7,v2,v8,v9,v10,v11,v17,v12,v13
    end
end)

# block kernel 23
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1881 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#742_prev#776, ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #delta#740, #hi#768, #lo#767, #start#741, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_87e37908387540ee924017f7dbe0e066(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        for v37 = 1:v17
            for v38 = 1:v19
                v16 .= Inf
                for v39 = 1:v18
                    v16[] <<min>>= (v0[Finch.follow(v39),v37] + v1[v39,v38])
                end
                if !isequal(v16[],Inf)
                    v15[v38,v37] <<min>>= v16[]
                end
            end
        end
        return v2,v3,v4,v1,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 24
# arguments: #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#742_prev#776, ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #delta#740, #hi#768, #lo#767, #start#741, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v19 = 1
    Finch.@finch_kernel function kernel_199dd995b93b47daa0ffb60efdfb1eb5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                if !isequal(v0[v37,v36],Inf)
                    for v38 = 1:v19
                        if !isequal((v0[v37,v36] + v1[v38,v37]),Inf)
                            v15[v38,v36] <<min>>= (v0[v37,v36] + v1[v38,v37])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v15,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 25
# arguments: #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#776, ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_frontier#742, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#769, #delta#740, #hi#768, #lo#767, #start#741, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_9bcd51e6806a49b58a2e8bf09ac0dcf7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v36,v37)
        v15 .= Inf
        for v38 = 1:v18
            for v39 = 1:v19
                if !isequal(ifelse(Finch.and(Finch.and((v0[v39,v38] >= v1[]),(v0[v39,v38] < v2[])),!isequal(min(v0[v39,v38],v3[v39,v38]),v3[v39,v38])),v0[v39,v38],Inf),Inf)
                    v15[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v39,v38] >= v1[]),(v0[v39,v38] < v2[])),!isequal(min(v0[v39,v38],v3[v39,v38]),v3[v39,v38])),v0[v39,v38],Inf)
                end
            end
        end
        for v40 = 1:v18
            for v41 = 1:v19
                v3[v41,v40] <<min>>= v0[v41,v40]
            end
        end
        v16 .= 0
        for v42 = 1:v36
            for v43 = 1:v37
                v16[] += !isequal(v15[v43,v42],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v15,v0,v10,v11,v12,v17,v13,v2,v1,v14,v3
    end
end)

# block kernel 26
# arguments: ##D_frontier#742_prev#776 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#777 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#791 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#743_new#788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#743_merged#789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#766 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#776, ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_frontier#742, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#769, #delta#740, #hi#768, #lo#767, #start#741, D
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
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
        v42 = 1
        v43 = 1
        v44 = 1
        v45 = 1
        v48 = 1
        v49 = 1
    Finch.@finch_kernel function kernel_33d88121078744809438c1b594071ee3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27,v42,v43,v44,v45,v48,v49)
        v16 .= false
        for v50 = 1:v22
            for v51 = 1:v23
                if !isequal(!isequal(v0[v51,v50],v1[v51,v50]),false)
                    v16[v51,v50] <<Finch.initwrite(false)>>= !isequal(v0[v51,v50],v1[v51,v50])
                end
            end
        end
        for v52 = 1:v42
            for v53 = 1:v43
                if v16[v53,v52]
                    v0[v53,v52] := v1[v53,v52]
                end
            end
        end
        v17 .= false
        for v54 = 1:v42
            for v55 = 1:v43
                if !isequal(v16[v55,v54],false)
                    for v56 = 1:v27
                        if !isequal(Finch.and(v16[v55,v54],v2[v56,v55]),false)
                            v17[v56,v54] |= Finch.and(v16[v55,v54],v2[v56,v55])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v57 = 1:v44
            for v58 = 1:v25
                if !isequal(v1[v58,v57],Inf)
                    for v59 = 1:v45
                        if !isequal((ifelse(v17[Finch.follow(v59),v57],0,Inf) + v1[v58,v57] + v3[v59,v58]),Inf)
                            v18[v59,v57] <<min>>= (ifelse(v17[Finch.follow(v59),v57],0,Inf) + v1[v58,v57] + v3[v59,v58])
                        end
                    end
                end
            end
        end
        v19 .= Inf
        for v60 = 1:v44
            for v61 = 1:v45
                if !isequal(ifelse(v17[v61,v60],v18[v61,v60],v4[v61,v60]),Inf)
                    v19[v61,v60] <<Finch.initwrite(Inf)>>= ifelse(v17[v61,v60],v18[v61,v60],v4[v61,v60])
                end
            end
        end
        v1 .= Inf
        for v62 = 1:v48
            for v63 = 1:v49
                if !isequal(ifelse(Finch.and(Finch.and((v19[v63,v62] >= v5[]),(v19[v63,v62] < v6[])),!isequal(min(v19[v63,v62],v7[v63,v62]),v7[v63,v62])),v19[v63,v62],Inf),Inf)
                    v1[v63,v62] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v19[v63,v62] >= v5[]),(v19[v63,v62] < v6[])),!isequal(min(v19[v63,v62],v7[v63,v62]),v7[v63,v62])),v19[v63,v62],Inf)
                end
            end
        end
        for v64 = 1:v48
            for v65 = 1:v49
                v7[v65,v64] <<min>>= v19[v65,v64]
            end
        end
        v20 .= 0
        for v66 = 1:v24
            for v67 = 1:v25
                v20[] += !isequal(v1[v67,v66],Inf)
            end
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v0,v8,v9,v10,v2,v11,v1,v19,v12,v3,v13,v21,v14,v6,v5,v15,v7
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#742_prev#778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#753_nonfill#796 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#753 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#764 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#741 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#750_T#813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#750_nonfill#790 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#750_stored#814 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#750 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#742 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#779 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#797 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#743_new#794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#743_merged#795 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#765 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#742_prev#778, ##G_H#753_nonfill#796, ##G_L#750_T#813, ##G_L#750_nonfill#790, ##G_L#750_stored#814, #D_reached#743, #G_H#753, #G_L#750, #bucket#764, #condition#770, #delta#740, #start#741, D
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v38 = 1
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v45 = 1
        v46 = 1
    Finch.@finch_kernel function kernel_e8072ace868145178ee5d9bc13cd0507(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26,v38,v39,v40,v41,v42,v45,v46)
        v14 .= Inf
        for v47 = 1:v21
            for v48 = 1:v22
                if !isequal(ifelse(Finch.and((v0[v48,v47] >= v1[]),(v0[v48,v47] < v2[])),v0[v48,v47],Inf),Inf)
                    v14[v48,v47] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v48,v47] >= v1[]),(v0[v48,v47] < v2[])),v0[v48,v47],Inf)
                end
            end
        end
        v15 .= false
        for v49 = 1:v23
            for v50 = 1:v24
                if !isequal(!isequal(v3[v50,v49],v14[v50,v49]),false)
                    v15[v50,v49] <<Finch.initwrite(false)>>= !isequal(v3[v50,v49],v14[v50,v49])
                end
            end
        end
        for v51 = 1:v39
            for v52 = 1:v40
                if v15[v52,v51]
                    v3[v52,v51] := v14[v52,v51]
                end
            end
        end
        v16 .= false
        for v53 = 1:v39
            for v54 = 1:v40
                if !isequal(v15[v54,v53],false)
                    for v55 = 1:v26
                        if !isequal(Finch.and(v15[v54,v53],v4[v55,v54]),false)
                            v16[v55,v53] |= Finch.and(v15[v54,v53],v4[v55,v54])
                        end
                    end
                end
            end
        end
        v17 .= Inf
        for v56 = 1:v41
            for v57 = 1:v38
                if !isequal(v14[v57,v56],Inf)
                    for v58 = 1:v42
                        if !isequal((ifelse(v16[Finch.follow(v58),v56],0,Inf) + v14[v57,v56] + v5[v58,v57]),Inf)
                            v17[v58,v56] <<min>>= (ifelse(v16[Finch.follow(v58),v56],0,Inf) + v14[v57,v56] + v5[v58,v57])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v59 = 1:v41
            for v60 = 1:v42
                if !isequal(ifelse(v16[v60,v59],v17[v60,v59],v6[v60,v59]),Inf)
                    v18[v60,v59] <<Finch.initwrite(Inf)>>= ifelse(v16[v60,v59],v17[v60,v59],v6[v60,v59])
                end
            end
        end
        for v61 = 1:v45
            for v62 = 1:v46
                v0[v62,v61] <<min>>= v18[v62,v61]
            end
        end
        v7[] += 1
        v19 .= 0
        for v63 = 1:v21
            for v64 = 1:v22
                v19[] += Finch.and((v0[v64,v63] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v64,v63],Inf))
            end
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v3,v4,v10,v11,v12,v18,v5,v13,v7,v20,v9,v8,v0
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#840 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#841 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#840, #init_arg#841, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_427cb3dea60c443abf425c67700c6232(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#838 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#838, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6af320e2a2a74f68b0942f2725276829(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#780, D, G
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
    Finch.@finch_kernel function kernel_2fca439636ef45ff8f1d112861083143(v0,v1,v2,v3,v4,v5,v7,v10,v11)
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

# block kernel 31
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#832 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#833 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#780, #init_arg#832, #init_arg#833, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4fb60c5b087d4d4e8036447e0d489dbd(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v3,v4,v2,v0
    end
end)

# block kernel 32
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#818_staged#2195 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#780, #G_T#818, D, G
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
    Finch.@finch_kernel function kernel_7d4eceeda23142f98396c746a9ccc06f(v0,v1,v2,v3,v4,v5,v6,v13,v14)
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

# block kernel 33
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#836 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#837 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#780, #G_T#818, #G_stored#819, #init_arg#836, #init_arg#837, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_47affe8c2c964382aa0d10d873d2e7ec(v0,v1,v2,v3,v4,v5,v6)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v5,v6,v0,v4
    end
end)

# block kernel 34
# arguments: #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#780, #G_T#818, #G_stored#819, #changed#834, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e31dbd4304441b5896e654e2e55eb7c(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#820 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#822 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_condition#823 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#780, #D_prev#835, #G_T#818, #G_stored#819, #active#781, #push_pull_condition#823, #push_pull_condition#824, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_43c2c87626144c5e854290b4f2ceb509(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v23)
        v5 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v5[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
            end
        end
        v6 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                if !isequal(ifelse(!isequal(v1[v27,v26],v0[v27,v26]),v0[v27,v26],Inf),Inf)
                    v6[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v27,v26],v0[v27,v26]),v0[v27,v26],Inf)
                end
            end
        end
        for v28 = 1:v22
            for v29 = 1:v23
                if !isequal(v6[v29,v28],Inf)
                    v1[v29,v28] := v0[v29,v28]
                end
            end
        end
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= (finch_size(v6,0) * finch_size(v2,0))
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= ((finch_size(v6,0) * min(finch_size(v6,1),finch_size(v3,0))) * (v4[] / max(min(finch_size(v6,1),finch_size(v3,0)),1)))
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= (finch_size(v2,0) * finch_size(v6,0))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.and((v7[] <= v8[]),(v7[] <= v9[]))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= Finch.and((v8[] < v7[]),(v8[] <= v9[]))
        return v1,v5,v2,v4,v6,v10,v11,v0,v3
    end
end)

# block kernel 36
# arguments: #active#781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2304 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_prev#780, #D_prev#835, #G_T#818, #G_stored#819, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.ShortCircuitScalar{Inf, Float64}()
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_f70533b2b3334d6a847f26f57c6b75b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= Inf
        for v23 = 1:v9
            for v24 = 1:v11
                v8 .= Inf
                for v25 = 1:v10
                    v8[] <<min>>= (v0[Finch.follow(v25),v23] + v1[v25,v24])
                end
                v7[v24,v23] <<min>>= v8[]
            end
        end
        return v2,v3,v1,v4,v5,v7,v6
    end
end)

# block kernel 37
# arguments: #active#781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#780, #D_prev#835, #G_T#818, #G_stored#819, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_cba575c32bc44c71bd3ede732bca51bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        v7 .= Inf
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    for v24 = 1:v11
                        v7[v24,v22] <<min>>= (v0[v23,v22] + v1[v24,v23])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1
    end
end)

# block kernel 38
# arguments: #active#781 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2405 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_prev#780, #D_prev#835, #G_T#818, #G_stored#819, D, D_new, G
# reuses kernel_f70533b2b3334d6a847f26f57c6b75b0

# block kernel 39
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#780 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#819 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#780, #G_T#818, #G_stored#819, #changed#834, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_97338b570d8a4aabb8cfd55e4a533932(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v20 = 1:v10
            for v21 = 1:v11
                v0[v21,v20] <<min>>= v1[v21,v20]
            end
        end
        v7 .= false
        for v22 = 1:v8
            for v23 = 1:v9
                v7[] |= !isequal(v0[v23,v22],v2[v23,v22])
            end
        end
        return v3,v4,v5,v7,v0,v6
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
    local D, _ok_772, _condition_773, _total_744, _count_745, _delta_740, _start_741, _ok_756, _condition_771, _bucket_757, _remaining_758, _condition_763, __G_T_808_found_825, _G_T_808, _init_arg_826, _init_arg_827, __G_T_808_staged_970, _G_stored_809, _G_nonfill_784, _lo_760, _hi_761, _D_frontier_742, _count_759, _condition_762, __D_frontier_742_prev_774, _push_pull_cost_810, _push_pull_cost_811, _push_pull_condition_812, _D_reached_743, _short_circuit_1141, _active_775, _active_result_785, __D_reached_743_new_782, __D_reached_743_merged_783, _G_L_750, _G_H_753, _bucket_764, _remaining_765, _condition_770, _lo_767, _hi_768, _count_766, _condition_769, __D_frontier_742_prev_776, __G_L_750_nonfill_800, _active_777, _active_result_801, __D_reached_743_new_798, __D_reached_743_merged_799, __D_frontier_742_prev_778, ___G_L_750_T_813_found_828, __G_L_750_T_813, _init_arg_829, _init_arg_830, ___G_L_750_T_813_staged_1596, __G_L_750_stored_814, __G_H_753_nonfill_796, __G_L_750_nonfill_790, _push_pull_cost_815, _push_pull_cost_816, _push_pull_condition_817, _short_circuit_1881, _active_result_791, __D_reached_743_new_788, __D_reached_743_merged_789, _active_779, _active_result_797, __D_reached_743_new_794, __D_reached_743_merged_795, _init_arg_840, _init_arg_841, _changed_838, _D_prev_780, D_new, __G_T_818_found_831, _G_T_818, _init_arg_832, _init_arg_833, __G_T_818_staged_2195, _G_stored_819, _init_arg_836, _init_arg_837, _changed_834, _D_prev_835, _active_781, _push_pull_cost_820, _push_pull_cost_821, _push_pull_cost_822, _push_pull_condition_823, _push_pull_condition_824, _short_circuit_2304, _short_circuit_2405
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_772 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_773, D, G, ) = kernel_51bd60f93de545cd84a48673c4256630(S, G, D, _ok_772, _condition_773, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_772 = glam_release!(_ok_772, glam_args)
    if _condition_773[]
        _condition_773 = glam_release!(_condition_773, glam_args)
        _total_744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_745 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_740 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_741 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _ok_756 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_771 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_771, _delta_740, _start_741, D, G, ) = kernel_53cccbfcebef47f89edf98fa4242846b(G, D, _total_744, _count_745, _delta_740, _start_741, _ok_756, _condition_771, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_745 = glam_release!(_count_745, glam_args)
        _ok_756 = glam_release!(_ok_756, glam_args)
        _total_744 = glam_release!(_total_744, glam_args)
        if _condition_771[]
            _condition_771 = glam_release!(_condition_771, glam_args)
            _bucket_757 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_758 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_757, _condition_763, _delta_740, _start_741, D, G, ) = kernel_7ef6a2358abc4dc0a83971805bb93391(_delta_740, _start_741, D, G, _bucket_757, _remaining_758, _condition_763)
            _remaining_758 = glam_release!(_remaining_758, glam_args)
            __G_T_808_found_825 = glam_has_transpose(G, (1, 0,))
            if __G_T_808_found_825[]
                __G_T_808_found_825 = glam_release!(__G_T_808_found_825, glam_args)
                _G_T_808 = glam_transpose(G, (1, 0,))
            else
                __G_T_808_found_825 = glam_release!(__G_T_808_found_825, glam_args)
                _init_arg_826 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_827 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (_bucket_757, _condition_763, _delta_740, _init_arg_826, _init_arg_827, _start_741, D, G, ) = kernel_4be6329fac5e448f9be187e295d21503(G, _bucket_757, _condition_763, _delta_740, _start_741, D, _init_arg_826, _init_arg_827)
                _init_arg_826 = glam_release!(_init_arg_826, glam_args)
                _init_arg_827 = glam_release!(_init_arg_827, glam_args)
                _G_T_808 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_808_staged_970 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_808, _bucket_757, _condition_763, _delta_740, _start_741, D, G, ) = kernel_fd66828607e84138885d36ca26910676(G, _bucket_757, _condition_763, _delta_740, _start_741, D, _G_T_808, __G_T_808_staged_970, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_808_staged_970, 0), finch_size(__G_T_808_staged_970, 1))
                __G_T_808_staged_970 = glam_release!(__G_T_808_staged_970, glam_args)
            end
            _G_stored_809 = glam_stored(G)
            _G_nonfill_784 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            (_G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _condition_763, _delta_740, _start_741, D, G, ) = kernel_d5eb3caad0514214b7300f0620af8142(G, _G_T_808, _G_stored_809, _bucket_757, _condition_763, _delta_740, _start_741, D, _G_nonfill_784, finch_size(G, 0), finch_size(G, 1))
            while _condition_763[]
                _condition_763 = glam_release!(_condition_763, glam_args)
                _lo_760 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_761 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_759 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_742, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _condition_762, _delta_740, _hi_761, _lo_760, _start_741, D, G, ) = kernel_9acc243d1a2846848eb28fd6bccd39ac(_start_741, _bucket_757, _delta_740, D, _G_T_808, _G_nonfill_784, _G_stored_809, G, _lo_760, _hi_761, _D_frontier_742, _count_759, _condition_762, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                _count_759 = glam_release!(_count_759, glam_args)
                while _condition_762[]
                    _condition_762 = glam_release!(_condition_762, glam_args)
                    __D_frontier_742_prev_774 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), ))
                    _push_pull_cost_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_811 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_742_prev_774, _D_frontier_742, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _delta_740, _hi_761, _lo_760, _push_pull_condition_812, _start_741, D, G, ) = kernel_354ebab49f974603acab0162125b6a52(_D_frontier_742, _G_T_808, G, _G_stored_809, _G_nonfill_784, _bucket_757, _delta_740, _hi_761, _lo_760, _start_741, D, __D_frontier_742_prev_774, _push_pull_cost_810, _push_pull_cost_811, _push_pull_condition_812, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                    _push_pull_cost_810 = glam_release!(_push_pull_cost_810, glam_args)
                    _push_pull_cost_811 = glam_release!(_push_pull_cost_811, glam_args)
                    if _push_pull_condition_812[]
                        _push_pull_condition_812 = glam_release!(_push_pull_condition_812, glam_args)
                        _D_reached_743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(_G_T_808, 0), ))
                        _short_circuit_1141 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_742_prev_774, _D_reached_743, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _delta_740, _hi_761, _lo_760, _start_741, D, G, ) = kernel_3978280551e942a092cb1546303456c6(_D_frontier_742, _G_T_808, __D_frontier_742_prev_774, _G_nonfill_784, _G_stored_809, _bucket_757, _delta_740, _hi_761, _lo_760, _start_741, D, G, _D_reached_743, _short_circuit_1141, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(_G_T_808, 0))
                        _D_frontier_742 = glam_release!(_D_frontier_742, glam_args)
                        _short_circuit_1141 = glam_release!(_short_circuit_1141, glam_args)
                    else
                        _push_pull_condition_812 = glam_release!(_push_pull_condition_812, glam_args)
                        _D_reached_743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(G, 1), ))
                        (__D_frontier_742_prev_774, _D_reached_743, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _delta_740, _hi_761, _lo_760, _start_741, D, G, ) = kernel_d692c56d6cd241b89cb33cc97a326354(_D_frontier_742, G, __D_frontier_742_prev_774, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _delta_740, _hi_761, _lo_760, _start_741, D, _D_reached_743, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(G, 1))
                        _D_frontier_742 = glam_release!(_D_frontier_742, glam_args)
                    end
                    _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_743, 0), finch_size(_D_reached_743, 1), ))
                    _count_759 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_742_prev_774, _D_frontier_742, _D_reached_743, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _condition_762, _delta_740, _hi_761, _lo_760, _start_741, D, G, ) = kernel_6a776e721c2e4de3b9c68f977791987e(_D_reached_743, _lo_760, _hi_761, D, __D_frontier_742_prev_774, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _delta_740, _start_741, G, _D_frontier_742, _count_759, _condition_762, finch_size(_D_reached_743, 0), finch_size(_D_reached_743, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                    _count_759 = glam_release!(_count_759, glam_args)
                    while _condition_762[]
                        _condition_762 = glam_release!(_condition_762, glam_args)
                        _active_775 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_742_prev_774, 0), finch_size(__D_frontier_742_prev_774, 1), ))
                        _active_result_785 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_742_prev_774, 0), finch_size(__D_frontier_742_prev_774, 1), ))
                        __D_reached_743_new_782 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_742_prev_774, 0), finch_size(__D_frontier_742_prev_774, 1), ))
                        __D_reached_743_merged_783 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_742_prev_774, 0), finch_size(__D_frontier_742_prev_774, 1), ))
                        _count_759 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_743, glam_args)
                        (__D_frontier_742_prev_774, _D_frontier_742, _D_reached_743, _G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _condition_762, _delta_740, _hi_761, _lo_760, _start_741, D, G, ) = kernel_23deaf39268e455197314a9dcf2490b0(__D_frontier_742_prev_774, _D_frontier_742, _G_nonfill_784, G, _D_reached_743, _lo_760, _hi_761, D, _G_T_808, _G_stored_809, _bucket_757, _delta_740, _start_741, _active_775, _active_result_785, __D_reached_743_new_782, __D_reached_743_merged_783, _count_759, _condition_762, finch_size(__D_frontier_742_prev_774, 0), finch_size(__D_frontier_742_prev_774, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(_G_nonfill_784, 1), finch_size(_active_775, 0), finch_size(_active_775, 1), finch_size(_active_result_785, 0), finch_size(_active_result_785, 1), finch_size(__D_reached_743_merged_783, 0), finch_size(__D_reached_743_merged_783, 1))
                        __D_reached_743_new_782 = glam_release!(__D_reached_743_new_782, glam_args)
                        _active_775 = glam_release!(_active_775, glam_args)
                        _active_result_785 = glam_release!(_active_result_785, glam_args)
                        _count_759 = glam_release!(_count_759, glam_args)
                    end
                    _condition_762 = glam_release!(_condition_762, glam_args)
                    break
                end
                _condition_762 = glam_release!(_condition_762, glam_args)
                _remaining_758 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_T_808, _G_nonfill_784, _G_stored_809, _bucket_757, _condition_763, _delta_740, _start_741, D, G, ) = kernel_b49a6fe4011544b184db2e3a7f3163dd(_bucket_757, D, _start_741, _delta_740, _G_T_808, _G_nonfill_784, _G_stored_809, G, _remaining_758, _condition_763, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_742 = glam_release!(_D_frontier_742, glam_args)
                _hi_761 = glam_release!(_hi_761, glam_args)
                _lo_760 = glam_release!(_lo_760, glam_args)
                _remaining_758 = glam_release!(_remaining_758, glam_args)
            end
            _condition_763 = glam_release!(_condition_763, glam_args)
            _G_T_808 = glam_release!(_G_T_808, glam_args)
            _G_nonfill_784 = glam_release!(_G_nonfill_784, glam_args)
            _G_stored_809 = glam_release!(_G_stored_809, glam_args)
            _bucket_757 = glam_release!(_bucket_757, glam_args)
            _delta_740 = glam_release!(_delta_740, glam_args)
            _start_741 = glam_release!(_start_741, glam_args)
        else
            _condition_771 = glam_release!(_condition_771, glam_args)
            _G_L_750 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_765 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_753, _G_L_750, _bucket_764, _condition_770, _delta_740, _start_741, D, ) = kernel_2daf001c935b40708d176575f3c2ac7b(_delta_740, G, _start_741, D, _G_L_750, _G_H_753, _bucket_764, _remaining_765, _condition_770, finch_size(G, 0), finch_size(G, 1))
            _remaining_765 = glam_release!(_remaining_765, glam_args)
            while _condition_770[]
                _condition_770 = glam_release!(_condition_770, glam_args)
                _lo_767 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_742, _G_H_753, _G_L_750, _bucket_764, _condition_769, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_b6c784be950644c181f005d0055e90ae(_start_741, _bucket_764, _delta_740, D, _G_H_753, _G_L_750, _lo_767, _hi_768, _D_frontier_742, _count_766, _condition_769, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                _count_766 = glam_release!(_count_766, glam_args)
                while _condition_769[]
                    _condition_769 = glam_release!(_condition_769, glam_args)
                    __D_frontier_742_prev_776 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), ))
                    _D_reached_743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), ))
                    _count_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_750_nonfill_800 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_750, 0), finch_size(_D_frontier_742, 1), ))
                    __D_frontier_742_prev_776, _D_frontier_742 = _D_frontier_742, __D_frontier_742_prev_776
                    (__D_frontier_742_prev_776, __G_L_750_nonfill_800, _D_frontier_742, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_769, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_fbe3ba0a20814288ba3aecd077fc2e43(_D_frontier_742, _G_L_750, _lo_767, _hi_768, D, _G_H_753, _bucket_764, _delta_740, _start_741, __D_frontier_742_prev_776, _D_reached_743, _count_766, _condition_769, __G_L_750_nonfill_800, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(_G_L_750, 0), finch_size(_G_L_750, 1), finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), finch_size(_D_reached_743, 0), finch_size(_D_reached_743, 1))
                    _count_766 = glam_release!(_count_766, glam_args)
                    while _condition_769[]
                        _condition_769 = glam_release!(_condition_769, glam_args)
                        _active_777 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                        _active_result_801 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                        __D_reached_743_new_798 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                        __D_reached_743_merged_799 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                        _count_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_743, glam_args)
                        (__D_frontier_742_prev_776, __G_L_750_nonfill_800, _D_frontier_742, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_769, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_b3fc42b9f37c4dba8b75bdda72903758(__D_frontier_742_prev_776, _D_frontier_742, __G_L_750_nonfill_800, _G_L_750, _D_reached_743, _lo_767, _hi_768, D, _G_H_753, _bucket_764, _delta_740, _start_741, _active_777, _active_result_801, __D_reached_743_new_798, __D_reached_743_merged_799, _count_766, _condition_769, finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(__G_L_750_nonfill_800, 1), finch_size(_active_777, 0), finch_size(_active_777, 1), finch_size(_active_result_801, 0), finch_size(_active_result_801, 1), finch_size(__D_reached_743_merged_799, 0), finch_size(__D_reached_743_merged_799, 1))
                        __D_reached_743_new_798 = glam_release!(__D_reached_743_new_798, glam_args)
                        _active_777 = glam_release!(_active_777, glam_args)
                        _active_result_801 = glam_release!(_active_result_801, glam_args)
                        _count_766 = glam_release!(_count_766, glam_args)
                    end
                    _condition_769 = glam_release!(_condition_769, glam_args)
                    break
                end
                _condition_769 = glam_release!(_condition_769, glam_args)
                _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_765 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_742_prev_778, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_770, _delta_740, _start_741, D, ) = kernel_e860f4955de048cd9460c21a77419218(D, _lo_767, _hi_768, _G_H_753, _bucket_764, _start_741, _delta_740, _G_L_750, _D_frontier_742, _D_reached_743, _remaining_765, _condition_770, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_753, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(_D_reached_743, 0), finch_size(_D_reached_743, 1))
                _hi_768 = glam_release!(_hi_768, glam_args)
                _lo_767 = glam_release!(_lo_767, glam_args)
                _remaining_765 = glam_release!(_remaining_765, glam_args)
                ___G_L_750_T_813_found_828 = glam_has_transpose(_G_L_750, (1, 0,))
                if ___G_L_750_T_813_found_828[]
                    ___G_L_750_T_813_found_828 = glam_release!(___G_L_750_T_813_found_828, glam_args)
                    __G_L_750_T_813 = glam_transpose(_G_L_750, (1, 0,))
                else
                    ___G_L_750_T_813_found_828 = glam_release!(___G_L_750_T_813_found_828, glam_args)
                    _init_arg_829 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _init_arg_830 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_frontier_742_prev_778, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_770, _delta_740, _init_arg_829, _init_arg_830, _start_741, D, ) = kernel_4f97ebb8e3184bd9bfba37e76e06841e(_G_L_750, __D_frontier_742_prev_778, _D_reached_743, _G_H_753, _bucket_764, _condition_770, _delta_740, _start_741, D, _init_arg_829, _init_arg_830)
                    _init_arg_829 = glam_release!(_init_arg_829, glam_args)
                    _init_arg_830 = glam_release!(_init_arg_830, glam_args)
                    __G_L_750_T_813 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_750, 1), finch_size(_G_L_750, 0), ))
                    ___G_L_750_T_813_staged_1596 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_750, 1), finch_size(_G_L_750, 0), ))
                    (__D_frontier_742_prev_778, __G_L_750_T_813, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_770, _delta_740, _start_741, D, ) = kernel_390a799cebf1434da207edcb3b7c98d2(_G_L_750, __D_frontier_742_prev_778, _D_reached_743, _G_H_753, _bucket_764, _condition_770, _delta_740, _start_741, D, __G_L_750_T_813, ___G_L_750_T_813_staged_1596, finch_size(_G_L_750, 0), finch_size(_G_L_750, 1), finch_size(___G_L_750_T_813_staged_1596, 0), finch_size(___G_L_750_T_813_staged_1596, 1))
                    ___G_L_750_T_813_staged_1596 = glam_release!(___G_L_750_T_813_staged_1596, glam_args)
                end
                __G_L_750_stored_814 = glam_stored(_G_L_750)
                __G_H_753_nonfill_796 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_H_753, 0), finch_size(_G_H_753, 1), ))
                __G_L_750_nonfill_790 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_750, 0), finch_size(_G_L_750, 1), ))
                (__D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_770, _delta_740, _start_741, D, ) = kernel_ce6ee2f8dc3d4b9194917ae411c91405(_G_H_753, _G_L_750, __D_frontier_742_prev_778, __G_L_750_T_813, __G_L_750_stored_814, _D_reached_743, _bucket_764, _condition_770, _delta_740, _start_741, D, __G_H_753_nonfill_796, __G_L_750_nonfill_790, finch_size(_G_H_753, 0), finch_size(_G_H_753, 1), finch_size(_G_L_750, 0), finch_size(_G_L_750, 1))
                while _condition_770[]
                    _condition_770 = glam_release!(_condition_770, glam_args)
                    _lo_767 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_frontier_742, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_769, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_151531aa2b3447e08a82457aa1da1a3c(_start_741, _bucket_764, _delta_740, D, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_reached_743, _G_H_753, _G_L_750, _lo_767, _hi_768, _D_frontier_742, _count_766, _condition_769, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                    _count_766 = glam_release!(_count_766, glam_args)
                    while _condition_769[]
                        _condition_769 = glam_release!(_condition_769, glam_args)
                        __D_frontier_742_prev_776 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), ))
                        _push_pull_cost_815 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_816 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_817 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_frontier_742, _G_H_753, _G_L_750, _bucket_764, _delta_740, _hi_768, _lo_767, _push_pull_condition_817, _start_741, D, ) = kernel_d6053d3df7044ed2ab7340077858ff97(_D_frontier_742, __G_L_750_T_813, _G_L_750, __G_L_750_stored_814, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_nonfill_790, _G_H_753, _bucket_764, _delta_740, _hi_768, _lo_767, _start_741, D, __D_frontier_742_prev_776, _push_pull_cost_815, _push_pull_cost_816, _push_pull_condition_817, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                        _D_reached_743 = glam_release!(_D_reached_743, glam_args)
                        _push_pull_cost_815 = glam_release!(_push_pull_cost_815, glam_args)
                        _push_pull_cost_816 = glam_release!(_push_pull_cost_816, glam_args)
                        if _push_pull_condition_817[]
                            _push_pull_condition_817 = glam_release!(_push_pull_condition_817, glam_args)
                            _D_reached_743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(__G_L_750_T_813, 0), ))
                            _short_circuit_1881 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_87e37908387540ee924017f7dbe0e066(_D_frontier_742, __G_L_750_T_813, __D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_nonfill_790, __G_L_750_stored_814, _G_H_753, _G_L_750, _bucket_764, _delta_740, _hi_768, _lo_767, _start_741, D, _D_reached_743, _short_circuit_1881, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(__G_L_750_T_813, 0))
                            _D_frontier_742 = glam_release!(_D_frontier_742, glam_args)
                            _short_circuit_1881 = glam_release!(_short_circuit_1881, glam_args)
                        else
                            _push_pull_condition_817 = glam_release!(_push_pull_condition_817, glam_args)
                            _D_reached_743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_742, 0), finch_size(_G_L_750, 1), ))
                            (__D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_199dd995b93b47daa0ffb60efdfb1eb5(_D_frontier_742, _G_L_750, __D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _G_H_753, _bucket_764, _delta_740, _hi_768, _lo_767, _start_741, D, _D_reached_743, finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(_G_L_750, 1))
                            _D_frontier_742 = glam_release!(_D_frontier_742, glam_args)
                        end
                        _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_743, 0), finch_size(_D_reached_743, 1), ))
                        _count_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_frontier_742, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_769, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_9bcd51e6806a49b58a2e8bf09ac0dcf7(_D_reached_743, _lo_767, _hi_768, D, __D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _G_H_753, _G_L_750, _bucket_764, _delta_740, _start_741, _D_frontier_742, _count_766, _condition_769, finch_size(_D_reached_743, 0), finch_size(_D_reached_743, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1))
                        _count_766 = glam_release!(_count_766, glam_args)
                        while _condition_769[]
                            _condition_769 = glam_release!(_condition_769, glam_args)
                            _active_777 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                            _active_result_791 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                            __D_reached_743_new_788 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                            __D_reached_743_merged_789 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), ))
                            _count_766 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _condition_769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_743, glam_args)
                            (__D_frontier_742_prev_776, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_frontier_742, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_769, _delta_740, _hi_768, _lo_767, _start_741, D, ) = kernel_33d88121078744809438c1b594071ee3(__D_frontier_742_prev_776, _D_frontier_742, __G_L_750_nonfill_790, _G_L_750, _D_reached_743, _lo_767, _hi_768, D, __D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_stored_814, _G_H_753, _bucket_764, _delta_740, _start_741, _active_777, _active_result_791, __D_reached_743_new_788, __D_reached_743_merged_789, _count_766, _condition_769, finch_size(__D_frontier_742_prev_776, 0), finch_size(__D_frontier_742_prev_776, 1), finch_size(_D_frontier_742, 0), finch_size(_D_frontier_742, 1), finch_size(__G_L_750_nonfill_790, 1), finch_size(_active_777, 0), finch_size(_active_777, 1), finch_size(_active_result_791, 0), finch_size(_active_result_791, 1), finch_size(__D_reached_743_merged_789, 0), finch_size(__D_reached_743_merged_789, 1))
                            __D_reached_743_new_788 = glam_release!(__D_reached_743_new_788, glam_args)
                            _active_777 = glam_release!(_active_777, glam_args)
                            _active_result_791 = glam_release!(_active_result_791, glam_args)
                            _count_766 = glam_release!(_count_766, glam_args)
                        end
                        _condition_769 = glam_release!(_condition_769, glam_args)
                        break
                    end
                    _condition_769 = glam_release!(_condition_769, glam_args)
                    _D_frontier_742 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_779 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_result_797 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_743_new_794 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_743_merged_795 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_765 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_743, glam_args)
                    (__D_frontier_742_prev_778, __G_H_753_nonfill_796, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _D_reached_743, _G_H_753, _G_L_750, _bucket_764, _condition_770, _delta_740, _start_741, D, ) = kernel_e8072ace868145178ee5d9bc13cd0507(D, _lo_767, _hi_768, __D_frontier_742_prev_778, __G_H_753_nonfill_796, _G_H_753, _D_reached_743, _bucket_764, _start_741, _delta_740, __G_L_750_T_813, __G_L_750_nonfill_790, __G_L_750_stored_814, _G_L_750, _D_frontier_742, _active_779, _active_result_797, __D_reached_743_new_794, __D_reached_743_merged_795, _remaining_765, _condition_770, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_742_prev_778, 0), finch_size(__D_frontier_742_prev_778, 1), finch_size(__G_H_753_nonfill_796, 1), finch_size(_D_frontier_742, 1), finch_size(_active_779, 0), finch_size(_active_779, 1), finch_size(_active_result_797, 0), finch_size(_active_result_797, 1), finch_size(__D_reached_743_merged_795, 0), finch_size(__D_reached_743_merged_795, 1))
                    __D_reached_743_new_794 = glam_release!(__D_reached_743_new_794, glam_args)
                    _D_frontier_742 = glam_release!(_D_frontier_742, glam_args)
                    _active_779 = glam_release!(_active_779, glam_args)
                    _active_result_797 = glam_release!(_active_result_797, glam_args)
                    _hi_768 = glam_release!(_hi_768, glam_args)
                    _lo_767 = glam_release!(_lo_767, glam_args)
                    _remaining_765 = glam_release!(_remaining_765, glam_args)
                end
                _condition_770 = glam_release!(_condition_770, glam_args)
                break
            end
            _condition_770 = glam_release!(_condition_770, glam_args)
            _G_H_753 = glam_release!(_G_H_753, glam_args)
            _G_L_750 = glam_release!(_G_L_750, glam_args)
            _bucket_764 = glam_release!(_bucket_764, glam_args)
            _delta_740 = glam_release!(_delta_740, glam_args)
            _start_741 = glam_release!(_start_741, glam_args)
        end
    else
        _condition_773 = glam_release!(_condition_773, glam_args)
        _init_arg_840 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_841 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_840, _init_arg_841, D, G, ) = kernel_427cb3dea60c443abf425c67700c6232(D, G, _init_arg_840, _init_arg_841)
        _init_arg_840 = glam_release!(_init_arg_840, glam_args)
        _init_arg_841 = glam_release!(_init_arg_841, glam_args)
        _changed_838 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_838, D, G, ) = kernel_6af320e2a2a74f68b0942f2725276829(D, G, _changed_838)
        while _changed_838[]
            _changed_838 = glam_release!(_changed_838, glam_args)
            _D_prev_780 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_780, D, G, ) = kernel_2fca439636ef45ff8f1d112861083143(D, G, _D_prev_780, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            __G_T_818_found_831 = glam_has_transpose(G, (1, 0,))
            if __G_T_818_found_831[]
                __G_T_818_found_831 = glam_release!(__G_T_818_found_831, glam_args)
                _G_T_818 = glam_transpose(G, (1, 0,))
            else
                __G_T_818_found_831 = glam_release!(__G_T_818_found_831, glam_args)
                _init_arg_832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (_D_prev_780, _init_arg_832, _init_arg_833, D, G, ) = kernel_4fb60c5b087d4d4e8036447e0d489dbd(G, _D_prev_780, D, _init_arg_832, _init_arg_833)
                _init_arg_832 = glam_release!(_init_arg_832, glam_args)
                _init_arg_833 = glam_release!(_init_arg_833, glam_args)
                _G_T_818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_818_staged_2195 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_780, _G_T_818, D, G, ) = kernel_7d4eceeda23142f98396c746a9ccc06f(G, _D_prev_780, D, _G_T_818, __G_T_818_staged_2195, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_818_staged_2195, 0), finch_size(__G_T_818_staged_2195, 1))
                __G_T_818_staged_2195 = glam_release!(__G_T_818_staged_2195, glam_args)
            end
            _G_stored_819 = glam_stored(G)
            _init_arg_836 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_837 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_prev_780, _G_T_818, _G_stored_819, _init_arg_836, _init_arg_837, D, G, ) = kernel_47affe8c2c964382aa0d10d873d2e7ec(D, _D_prev_780, _G_T_818, _G_stored_819, G, _init_arg_836, _init_arg_837)
            _init_arg_836 = glam_release!(_init_arg_836, glam_args)
            _init_arg_837 = glam_release!(_init_arg_837, glam_args)
            _changed_834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_780, _G_T_818, _G_stored_819, _changed_834, D, G, ) = kernel_5e31dbd4304441b5896e654e2e55eb7c(_D_prev_780, _G_T_818, _G_stored_819, D, G, _changed_834)
            while _changed_834[]
                _changed_834 = glam_release!(_changed_834, glam_args)
                _D_prev_835 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_781 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _push_pull_cost_820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _push_pull_cost_821 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_822 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _push_pull_condition_823 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _push_pull_condition_824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_780, _D_prev_835, _G_T_818, _G_stored_819, _active_781, _push_pull_condition_823, _push_pull_condition_824, D, G, ) = kernel_43c2c87626144c5e854290b4f2ceb509(D, _D_prev_780, _G_T_818, G, _G_stored_819, _D_prev_835, _active_781, _push_pull_cost_820, _push_pull_cost_821, _push_pull_cost_822, _push_pull_condition_823, _push_pull_condition_824, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_780, 0), finch_size(_D_prev_780, 1), finch_size(_active_781, 0), finch_size(_active_781, 1))
                _push_pull_cost_820 = glam_release!(_push_pull_cost_820, glam_args)
                _push_pull_cost_821 = glam_release!(_push_pull_cost_821, glam_args)
                _push_pull_cost_822 = glam_release!(_push_pull_cost_822, glam_args)
                if _push_pull_condition_823[]
                    _push_pull_condition_823 = glam_release!(_push_pull_condition_823, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_781, 0), finch_size(_G_T_818, 0), ))
                    _short_circuit_2304 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_prev_780, _D_prev_835, _G_T_818, _G_stored_819, D, D_new, G, ) = kernel_f70533b2b3334d6a847f26f57c6b75b0(_active_781, _G_T_818, _D_prev_780, _D_prev_835, _G_stored_819, D, G, D_new, _short_circuit_2304, finch_size(_active_781, 0), finch_size(_active_781, 1), finch_size(_G_T_818, 0))
                    _active_781 = glam_release!(_active_781, glam_args)
                    _push_pull_condition_824 = glam_release!(_push_pull_condition_824, glam_args)
                    _short_circuit_2304 = glam_release!(_short_circuit_2304, glam_args)
                else
                    _push_pull_condition_823 = glam_release!(_push_pull_condition_823, glam_args)
                    if _push_pull_condition_824[]
                        _push_pull_condition_824 = glam_release!(_push_pull_condition_824, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_781, 0), finch_size(G, 1), ))
                        (_D_prev_780, _D_prev_835, _G_T_818, _G_stored_819, D, D_new, G, ) = kernel_cba575c32bc44c71bd3ede732bca51bf(_active_781, G, _D_prev_780, _D_prev_835, _G_T_818, _G_stored_819, D, D_new, finch_size(_active_781, 0), finch_size(_active_781, 1), finch_size(G, 1))
                        _active_781 = glam_release!(_active_781, glam_args)
                    else
                        _push_pull_condition_824 = glam_release!(_push_pull_condition_824, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_781, 0), finch_size(_G_T_818, 0), ))
                        _short_circuit_2405 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (_D_prev_780, _D_prev_835, _G_T_818, _G_stored_819, D, D_new, G, ) = kernel_f70533b2b3334d6a847f26f57c6b75b0(_active_781, _G_T_818, _D_prev_780, _D_prev_835, _G_stored_819, D, G, D_new, _short_circuit_2405, finch_size(_active_781, 0), finch_size(_active_781, 1), finch_size(_G_T_818, 0))
                        _active_781 = glam_release!(_active_781, glam_args)
                        _short_circuit_2405 = glam_release!(_short_circuit_2405, glam_args)
                    end
                end
                _changed_834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_780, _G_T_818, _G_stored_819, _changed_834, D, G, ) = kernel_97338b570d8a4aabb8cfd55e4a533932(D, D_new, _D_prev_835, _D_prev_780, _G_T_818, _G_stored_819, G, _changed_834, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                _D_prev_835 = glam_release!(_D_prev_835, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_834 = glam_release!(_changed_834, glam_args)
            break
        end
        _changed_838 = glam_release!(_changed_838, glam_args)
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
