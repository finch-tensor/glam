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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2441 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2441, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_2bb33a9afd5a4e9ebefa8913aa17a9e9(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#2473 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2474, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_8034deb97750420ea10efb635d569a18(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#2447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2448 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#2457 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2472, #delta#2443, #start#2444, D, G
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
    Finch.@finch_kernel function kernel_5b8e93058cbd45179dc5b97e307799e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2459 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#2458, #condition#2464, #delta#2443, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_227d03d2d62145a687b85e5fb5448c03(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2558 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2559 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#2458, #condition#2464, #delta#2443, #init_arg#2558, #init_arg#2559, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_779db730883b4628af5e69e68fe12d48(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v7,v4,v5,v0
    end
end)

# block kernel 5
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2504_staged#2701 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#2504, #bucket#2458, #condition#2464, #delta#2443, #start#2444, D, G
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
    Finch.@finch_kernel function kernel_08f5bac8cafe46c49d5fed71203df96b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v14)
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

# block kernel 6
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #condition#2464, #delta#2443, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_396c226b273f437c9376a61034bfa21b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        for v17 = 1:v9
            for v18 = 1:v10
                if !isequal(!isequal(v0[v18,v17],Inf),false)
                    v8[v18,v17] <<Finch.initwrite(false)>>= !isequal(v0[v18,v17],Inf)
                end
            end
        end
        return v1,v2,v8,v3,v4,v5,v6,v7,v0
    end
end)

# block kernel 7
# arguments: #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2460 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2445, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #condition#2463, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_840e0ef5ff4b4db292e6593292f6f845(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v22 = 1:v13
            if !isequal(ifelse(Finch.and((v3[v22] >= v8[]),(v3[v22] < v9[])),v3[v22],Inf),Inf)
                v10[v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v22] >= v8[]),(v3[v22] < v9[])),v3[v22],Inf)
            end
        end
        v11 .= 0
        for v23 = 1:v21
            v11[] += !isequal(v10[v23],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v10,v4,v5,v6,v1,v12,v2,v9,v8,v0,v3,v7
    end
end)

# block kernel 8
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2475, #D_frontier#2445, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_7628c93dccea433da2c0bfd614a03c10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v11,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 9
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_stored#2505 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2508 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2475, #D_frontier#2445, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #push_pull_condition#2510, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
    Finch.@finch_kernel function kernel_70a6788b92b8445aa6d032c317f82f9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= 0.0
        for v27 = 1:v17
            v13[] += ifelse(!isequal(v0[v27],Inf),v1[v27],0.0)
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v13[] / max(min(v3[],finch_size(v4,0)),1)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v5,v0,v2,v1,v6,v7,v8,v9,v10,v16,v11,v12,v4
    end
end)

# block kernel 10
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2903 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2445_prev#2475, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c458b125a8094f849887a820eaa70acd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        for v25 = 1:v15
            v13 .= Inf
            for v26 = 1:v14
                v13[] <<min>>= (v0[Finch.follow(v26)] + v1[v26,v25])
            end
            if !isequal(v13[],Inf)
                v12[v25] <<min>>= v13[]
            end
        end
        return v2,v12,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2475, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_d99f634a8c8e4784934833d6063507b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= Inf
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                for v25 = 1:v15
                    if !isequal((v0[v24] + v1[v25,v24]),Inf)
                        v12[v25] <<min>>= (v0[v24] + v1[v25,v24])
                    end
                end
            end
        end
        return v2,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 12
# arguments: #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2460 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2475, #D_frontier#2445, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #condition#2463, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_3a82f03a915e45ab8769548e8cbf09ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v25)
        v12 .= Inf
        for v26 = 1:v15
            if !isequal(ifelse(Finch.and(Finch.and((v0[v26] >= v1[]),(v0[v26] < v2[])),!isequal(min(v0[v26],v3[v26]),v3[v26])),v0[v26],Inf),Inf)
                v12[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v26] >= v1[]),(v0[v26] < v2[])),!isequal(min(v0[v26],v3[v26]),v3[v26])),v0[v26],Inf)
            end
        end
        for v27 = 1:v15
            v3[v27] <<min>>= v0[v27]
        end
        v13 .= 0
        for v28 = 1:v25
            v13[] += !isequal(v12[v28],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v12,v0,v5,v6,v7,v8,v14,v9,v2,v1,v10,v3,v11
    end
end)

# block kernel 13
# arguments: ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#2476 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2486 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#2445_prev#2475, #D_frontier#2445, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #active_result#2486, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v18 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_7ae322b70ea44b85a73b872e5f03c187(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v26)
        v13 .= false
        for v28 = 1:v15
            if !isequal(!isequal(v0[v28],v1[v28]),false)
                v13[v28] <<Finch.initwrite(false)>>= !isequal(v0[v28],v1[v28])
            end
        end
        for v29 = 1:v26
            if v13[v29]
                v0[v29] := v1[v29]
            end
        end
        v14 .= false
        for v30 = 1:v26
            if !isequal(v13[v30],false)
                for v31 = 1:v18
                    if !isequal(Finch.and(v13[v30],v2[v31,v30]),false)
                        v14[v31] |= Finch.and(v13[v30],v2[v31,v30])
                    end
                end
            end
        end
        return v0,v1,v3,v4,v5,v2,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 14
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2486_stored#2512 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_stored#2513 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#2486 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2516 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2518 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2475, #D_frontier#2445, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #active_result#2486, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #push_pull_condition#2518, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
    Finch.@finch_kernel function kernel_a473f547f2504fe684647a8a10b86986(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        for v32 = 1:v20
            v16[] += ifelse(!isequal(v0[v32],Inf),v1[v32],0.0)
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v16[] / max(min(v4[],finch_size(v5,0)),1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v6,v0,v7,v3,v1,v8,v9,v10,v11,v12,v13,v19,v14,v15,v5
    end
end)

# block kernel 15
# arguments: #active_result#2486 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2446_new#2483 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3128 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2445_prev#2475, ##D_reached#2446_new#2483, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #active_result#2486, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_35f40adbda524c1fa514e2ec71c7bb42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v29 = 1:v16
            if !isequal(v0[v29],false)
                v15 .= Inf
                for v30 = 1:v17
                    v15[] <<min>>= (ifelse(v0[v29],0,Inf) + v1[Finch.follow(v30)] + v2[v30,v29])
                end
                if !isequal(v15[],Inf)
                    v14[v29] <<min>>= v15[]
                end
            end
        end
        return v3,v14,v4,v2,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 16
# arguments: #active_result#2486 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2483 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2475, ##D_reached#2446_new#2483, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #active_result#2486, #bucket#2458, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_306948f8d1ee4ce5a7d9d805e4b6b6ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v28 = 1:v16
            if !isequal(v1[v28],Inf)
                for v29 = 1:v15
                    if !isequal((ifelse(v0[Finch.follow(v29)],0,Inf) + v1[v28] + v2[v29,v28]),Inf)
                        v14[v29] <<min>>= (ifelse(v0[Finch.follow(v29)],0,Inf) + v1[v28] + v2[v29,v28])
                    end
                end
            end
        end
        return v3,v14,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v2
    end
end)

# block kernel 17
# arguments: #active_result#2486 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2446_new#2483 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2475 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2446_merged#2484 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2460 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2475, #D_frontier#2445, #D_reached#2446, #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #condition#2463, #delta#2443, #hi#2462, #lo#2461, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_82bbd43fb8f44112bbc5e194ddb40b93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v31)
        v14 .= Inf
        for v32 = 1:v18
            if !isequal(ifelse(v0[v32],v1[v32],v2[v32]),Inf)
                v14[v32] <<Finch.initwrite(Inf)>>= ifelse(v0[v32],v1[v32],v2[v32])
            end
        end
        v15 .= Inf
        for v33 = 1:v30
            if !isequal(ifelse(Finch.and(Finch.and((v14[v33] >= v3[]),(v14[v33] < v4[])),!isequal(min(v14[v33],v5[v33]),v5[v33])),v14[v33],Inf),Inf)
                v15[v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v33] >= v3[]),(v14[v33] < v4[])),!isequal(min(v14[v33],v5[v33]),v5[v33])),v14[v33],Inf)
            end
        end
        for v34 = 1:v30
            v5[v34] <<min>>= v14[v34]
        end
        v16 .= 0
        for v35 = 1:v31
            v16[] += !isequal(v15[v35],Inf)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v6,v15,v14,v7,v8,v9,v10,v17,v11,v4,v3,v12,v5,v13
    end
end)

# block kernel 18
# arguments: #bucket#2458 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2504 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2507 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_nonfill#2485 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#2459 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#2504, #G_degree#2507, #G_nonfill#2485, #bucket#2458, #condition#2464, #delta#2443, #start#2444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
    Finch.@finch_kernel function kernel_a200ba0867ee4ded8b6c161326840d30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v0[] += 1
        v8 .= 0
        for v18 = 1:v10
            v8[] += Finch.and((v1[v18] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v18],Inf))
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 19
# arguments: #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2466 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #start#2444, D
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
    Finch.@finch_kernel function kernel_3d666bf02dc04f1bb15bc6a7c0c69d16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 20
# arguments: #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2467 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2445, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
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
    Finch.@finch_kernel function kernel_a04380cdb8cb41dbaccddea7fbd4e2d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 21
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2467 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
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
    Finch.@finch_kernel function kernel_a1525819c77540d897f9b81637c6753b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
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

# block kernel 22
# arguments: #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2561 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2562 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#2445_prev#2477, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #init_arg#2561, #init_arg#2562, #lo#2468, #start#2444, D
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
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_39d2e0a6d4214bff8ad9039b6442b5d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v12,v13,v9,v10,v11
    end
end)

# block kernel 23
# arguments: #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2451_T#2519_staged#3416 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2445_prev#2477, ##G_L#2451_T#2519, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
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
    Finch.@finch_kernel function kernel_763b341428f34a90914b45f14cf78894(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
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

# block kernel 24
# arguments: #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2523 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_nonfill#2499 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#2445_prev#2477, ##G_L#2451_T#2519, ##G_L#2451_degree#2523, ##G_L#2451_nonfill#2499, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
    Finch.@finch_kernel function kernel_615642ff482c44488d5660c16961ed5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v28 = 1:v15
            for v29 = 1:v16
                if !isequal(!isequal(v0[v29,v28],Inf),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],Inf)
                end
            end
        end
        return v1,v2,v3,v14,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 25
# arguments: ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_nonfill#2499 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2523 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2478 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#2445_prev#2477, ##G_L#2451_T#2519, ##G_L#2451_degree#2523, ##G_L#2451_nonfill#2499, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2500, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v19 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_21560a9b35cb4aa1950978fa99fc1f4a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19,v29)
        v14 .= false
        for v31 = 1:v16
            if !isequal(!isequal(v0[v31],v1[v31]),false)
                v14[v31] <<Finch.initwrite(false)>>= !isequal(v0[v31],v1[v31])
            end
        end
        for v32 = 1:v29
            if v14[v32]
                v0[v32] := v1[v32]
            end
        end
        v15 .= false
        for v33 = 1:v29
            if !isequal(v14[v33],false)
                for v34 = 1:v19
                    if !isequal(Finch.and(v14[v33],v2[v34,v33]),false)
                        v15[v34] |= Finch.and(v14[v33],v2[v34,v33])
                    end
                end
            end
        end
        return v0,v3,v4,v2,v1,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 26
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_degree#2523 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2500_stored#2520 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_stored#2521 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_nonfill#2499 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2524 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2525 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2526 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, ##G_L#2451_T#2519, ##G_L#2451_degree#2523, ##G_L#2451_nonfill#2499, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2500, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #push_pull_condition#2526, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
    Finch.@finch_kernel function kernel_aa01051c5a534a4ab577df2e92e5f75e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        for v35 = 1:v21
            v17[] += ifelse(!isequal(v0[v35],Inf),v1[v35],0.0)
        end
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v17[] / max(min(v4[],finch_size(v5,0)),1))))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v1,v7,v0,v8,v9,v5,v10,v11,v12,v13,v14,v20,v15,v16
    end
end)

# block kernel 27
# arguments: #active_result#2500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_degree#2523 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2499 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3614 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2445_prev#2477, ##D_reached#2446_new#2497, ##G_L#2451_T#2519, ##G_L#2451_degree#2523, ##G_L#2451_nonfill#2499, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2500, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_2d422dcea04c4b81bd7ec5007f2c14d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        for v32 = 1:v17
            if !isequal(v0[v32],false)
                v16 .= Inf
                for v33 = 1:v18
                    v16[] <<min>>= (ifelse(v0[v32],0,Inf) + v1[Finch.follow(v33)] + v2[v33,v32])
                end
                if !isequal(v16[],Inf)
                    v15[v32] <<min>>= v16[]
                end
            end
        end
        return v3,v15,v2,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 28
# arguments: #active_result#2500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2523 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2499 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2477, ##D_reached#2446_new#2497, ##G_L#2451_T#2519, ##G_L#2451_degree#2523, ##G_L#2451_nonfill#2499, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2500, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_4a6cd0c4bb114bca872f31741905fdcb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v31 = 1:v17
            if !isequal(v1[v31],Inf)
                for v32 = 1:v16
                    if !isequal((ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31]),Inf)
                        v15[v32] <<min>>= (ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31])
                    end
                end
            end
        end
        return v3,v15,v4,v5,v6,v7,v8,v2,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 29
# arguments: #active_result#2500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2446_new#2497 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2519 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2523 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2499 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2446_merged#2498 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2467 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, ##G_L#2451_T#2519, ##G_L#2451_degree#2523, ##G_L#2451_nonfill#2499, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_d994e536b36840458a6f61661e6980f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v33,v34)
        v15 .= Inf
        for v35 = 1:v19
            if !isequal(ifelse(v0[v35],v1[v35],v2[v35]),Inf)
                v15[v35] <<Finch.initwrite(Inf)>>= ifelse(v0[v35],v1[v35],v2[v35])
            end
        end
        v16 .= Inf
        for v36 = 1:v33
            if !isequal(ifelse(Finch.and(Finch.and((v15[v36] >= v3[]),(v15[v36] < v4[])),!isequal(min(v15[v36],v5[v36]),v5[v36])),v15[v36],Inf),Inf)
                v16[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v15[v36] >= v3[]),(v15[v36] < v4[])),!isequal(min(v15[v36],v5[v36]),v5[v36])),v15[v36],Inf)
            end
        end
        for v37 = 1:v33
            v5[v37] <<min>>= v15[v37]
        end
        v17 .= 0
        for v38 = 1:v34
            v17[] += !isequal(v16[v38],Inf)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v16,v15,v10,v11,v12,v18,v13,v4,v3,v14,v5
    end
end)

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#2466 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2479, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #start#2444, D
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
    Finch.@finch_kernel function kernel_8413b18bb5ff41bf85d7b2515e7e6d11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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

# block kernel 31
# arguments: #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2564 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2565 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#2445_prev#2479, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #init_arg#2564, #init_arg#2565, #start#2444, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f25359775af84331986f695a599a1296(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v6,v9,v10,v7,v8
    end
end)

# block kernel 32
# arguments: #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2451_T#2527_staged#3802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2445_prev#2479, ##G_L#2451_T#2527, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #start#2444, D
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
    Finch.@finch_kernel function kernel_ee30e3f2fb184ca8b2162042b36e1846(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v21)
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

# block kernel 33
# arguments: #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2567 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2568 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#2445_prev#2479, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #init_arg#2567, #init_arg#2568, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_80a51ea0f6fd4fa78dbb7b6d447ecd1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v11,v12,v9,v10
    end
end)

# block kernel 34
# arguments: #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2454_T#2542_staged#3876 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_6f005694fe9241c08a95c23999463bbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v26)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v12[v27,v28] <<Finch.initwrite(Inf)>>= v0[v28,v27]
                end
            end
        end
        v11 .= Inf
        for v29 = 1:v25
            for v30 = 1:v26
                if !isequal(v12[v30,v29],Inf)
                    v11[v30,v29] <<Finch.initwrite(Inf)>>= v12[v30,v29]
                end
            end
        end
        return v1,v11,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 35
# arguments: #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_842e435a173448d7b40782adec1f7952(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v13 .= false
        for v32 = 1:v15
            for v33 = 1:v16
                if !isequal(!isequal(v0[v33,v32],Inf),false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= !isequal(v0[v33,v32],Inf)
                end
            end
        end
        v14 .= false
        for v34 = 1:v17
            for v35 = 1:v18
                if !isequal(!isequal(v1[v35,v34],Inf),false)
                    v14[v35,v34] <<Finch.initwrite(false)>>= !isequal(v1[v35,v34],Inf)
                end
            end
        end
        return v2,v3,v4,v13,v5,v6,v14,v7,v0,v1,v8,v9,v10,v11,v12
    end
end)

# block kernel 36
# arguments: #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2467 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_5a462c7e2dc746c0a1a4c2186a109182(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v36)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v16 .= Inf
        for v37 = 1:v19
            if !isequal(ifelse(Finch.and((v3[v37] >= v14[]),(v3[v37] < v15[])),v3[v37],Inf),Inf)
                v16[v37] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v37] >= v14[]),(v3[v37] < v15[])),v3[v37],Inf)
            end
        end
        v17 .= 0
        for v38 = 1:v36
            v17[] += !isequal(v16[v38],Inf)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v16,v11,v12,v13,v1,v18,v2,v15,v14,v0,v3
    end
end)

# block kernel 37
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #G_H#2454, #G_L#2451, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_0c40a7cf19644c9a977eb21e1685f4b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v35 = 1:v17
            if !isequal(v0[v35],Inf)
                v16[v35] <<Finch.initwrite(Inf)>>= v0[v35]
            end
        end
        return v16,v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 38
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_stored#2528 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2531 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2533 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #G_H#2454, #G_L#2451, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #push_pull_condition#2533, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
    Finch.@finch_kernel function kernel_7a6656be08534cddbf37fa85fa82ead9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        for v40 = 1:v22
            v18[] += ifelse(!isequal(v0[v40],Inf),v1[v40],0.0)
        end
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v18[] / max(min(v3[],finch_size(v4,0)),1)))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v5,v6,v7,v8,v9,v2,v1,v10,v0,v11,v4,v12,v13,v14,v15,v21,v16,v17
    end
end)

# block kernel 39
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#4209 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8af9c1d8c267451887b72bc48dc5f1f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= Inf
        for v38 = 1:v20
            v18 .= Inf
            for v39 = 1:v19
                v18[] <<min>>= (v0[Finch.follow(v39)] + v1[v39,v38])
            end
            if !isequal(v18[],Inf)
                v17[v38] <<min>>= v18[]
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 40
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_ae3cc5db2dfa4c0fa550ec3374777588(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v17 .= Inf
        for v37 = 1:v18
            if !isequal(v0[v37],Inf)
                for v38 = 1:v20
                    if !isequal((v0[v37] + v1[v38,v37]),Inf)
                        v17[v38] <<min>>= (v0[v37] + v1[v38,v37])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v17,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 41
# arguments: #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2467 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_6e40b349440444d29b9451557d944f5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v38)
        v17 .= Inf
        for v39 = 1:v20
            if !isequal(ifelse(Finch.and(Finch.and((v0[v39] >= v1[]),(v0[v39] < v2[])),!isequal(min(v0[v39],v3[v39]),v3[v39])),v0[v39],Inf),Inf)
                v17[v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v39] >= v1[]),(v0[v39] < v2[])),!isequal(min(v0[v39],v3[v39]),v3[v39])),v0[v39],Inf)
            end
        end
        for v40 = 1:v20
            v3[v40] <<min>>= v0[v40]
        end
        v18 .= 0
        for v41 = 1:v38
            v18[] += !isequal(v17[v41],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v17,v0,v12,v13,v14,v19,v15,v2,v1,v16,v3
    end
end)

# block kernel 42
# arguments: ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2478 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2491 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2491, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v23 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_c42d03cfbcee40c182935f8ada557710(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v23,v39)
        v18 .= false
        for v41 = 1:v20
            if !isequal(!isequal(v0[v41],v1[v41]),false)
                v18[v41] <<Finch.initwrite(false)>>= !isequal(v0[v41],v1[v41])
            end
        end
        for v42 = 1:v39
            if v18[v42]
                v0[v42] := v1[v42]
            end
        end
        v19 .= false
        for v43 = 1:v39
            if !isequal(v18[v43],false)
                for v44 = 1:v23
                    if !isequal(Finch.and(v18[v43],v2[v44,v43]),false)
                        v19[v44] |= Finch.and(v18[v43],v2[v44,v43])
                    end
                end
            end
        end
        return v0,v3,v4,v5,v6,v7,v8,v2,v1,v9,v10,v11,v19,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 43
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2491_stored#2535 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_stored#2536 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2491 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2539 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2491, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #push_pull_condition#2541, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = 1
    Finch.@finch_kernel function kernel_0c0a19f897de4b068cc50951312d13f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v21 .= 0.0
        for v45 = 1:v25
            v21[] += ifelse(!isequal(v0[v45],Inf),v1[v45],0.0)
        end
        v22 .= 0
        v22[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v21[] / max(min(v4[],finch_size(v5,0)),1))))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v6,v7,v8,v9,v10,v3,v1,v11,v0,v12,v13,v5,v14,v15,v16,v17,v18,v24,v19,v20
    end
end)

# block kernel 44
# arguments: #active_result#2491 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#4524 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##D_reached#2446_new#2488, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2491, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_3ccc92e0d0d5453baed48db0ad97a268(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= Inf
        for v42 = 1:v21
            if !isequal(v0[v42],false)
                v20 .= Inf
                for v43 = 1:v22
                    v20[] <<min>>= (ifelse(v0[v42],0,Inf) + v1[Finch.follow(v43)] + v2[v43,v42])
                end
                if !isequal(v20[],Inf)
                    v19[v42] <<min>>= v20[]
                end
            end
        end
        return v3,v4,v19,v5,v6,v7,v2,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 45
# arguments: #active_result#2491 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##D_reached#2446_new#2488, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2491, #bucket#2465, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_0949ee21fac6454eb57a9314a3c094e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= Inf
        for v41 = 1:v21
            if !isequal(v1[v41],Inf)
                for v42 = 1:v20
                    if !isequal((ifelse(v0[Finch.follow(v42)],0,Inf) + v1[v41] + v2[v42,v41]),Inf)
                        v19[v42] <<min>>= (ifelse(v0[Finch.follow(v42)],0,Inf) + v1[v41] + v2[v42,v41])
                    end
                end
            end
        end
        return v3,v4,v19,v5,v6,v7,v8,v9,v10,v11,v12,v2,v0,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 46
# arguments: #active_result#2491 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2446_new#2488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2477 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2446_merged#2489 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2467 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2470 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2477, ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2470, #delta#2443, #hi#2469, #lo#2468, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v43 = 1
        v44 = 1
    Finch.@finch_kernel function kernel_ed8ec46f769a453c84ce30ac9ab6e40d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v43,v44)
        v19 .= Inf
        for v45 = 1:v23
            if !isequal(ifelse(v0[v45],v1[v45],v2[v45]),Inf)
                v19[v45] <<Finch.initwrite(Inf)>>= ifelse(v0[v45],v1[v45],v2[v45])
            end
        end
        v20 .= Inf
        for v46 = 1:v43
            if !isequal(ifelse(Finch.and(Finch.and((v19[v46] >= v3[]),(v19[v46] < v4[])),!isequal(min(v19[v46],v5[v46]),v5[v46])),v19[v46],Inf),Inf)
                v20[v46] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v19[v46] >= v3[]),(v19[v46] < v4[])),!isequal(min(v19[v46],v5[v46]),v5[v46])),v19[v46],Inf)
            end
        end
        for v47 = 1:v43
            v5[v47] <<min>>= v19[v47]
        end
        v21 .= 0
        for v48 = 1:v44
            v21[] += !isequal(v20[v48],Inf)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > 0)
        return v6,v7,v8,v9,v10,v11,v12,v13,v20,v19,v14,v15,v16,v22,v17,v4,v3,v18,v5
    end
end)

# block kernel 47
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#2468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#2480 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2496 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2496, #bucket#2465, #delta#2443, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
        v20 = 1
        v22 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_3ae82a1273a54ae5b33e9d48b1c9ac08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v37)
        v16 .= Inf
        for v39 = 1:v19
            if !isequal(ifelse(Finch.and((v0[v39] >= v1[]),(v0[v39] < v2[])),v0[v39],Inf),Inf)
                v16[v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v39] >= v1[]),(v0[v39] < v2[])),v0[v39],Inf)
            end
        end
        v17 .= false
        for v40 = 1:v20
            if !isequal(!isequal(v3[v40],v16[v40]),false)
                v17[v40] <<Finch.initwrite(false)>>= !isequal(v3[v40],v16[v40])
            end
        end
        for v41 = 1:v37
            if v17[v41]
                v3[v41] := v16[v41]
            end
        end
        v18 .= false
        for v42 = 1:v37
            if !isequal(v17[v42],false)
                for v43 = 1:v22
                    if !isequal(Finch.and(v17[v42],v4[v43,v42]),false)
                        v18[v43] |= Finch.and(v17[v42],v4[v43,v42])
                    end
                end
            end
        end
        return v3,v5,v6,v4,v7,v8,v9,v16,v10,v11,v12,v18,v13,v14,v15,v0
    end
end)

# block kernel 48
# arguments: #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2496_stored#2543 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_stored#2544 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2496 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2547 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2549 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_frontier#2445, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2496, #bucket#2465, #delta#2443, #push_pull_condition#2549, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
    Finch.@finch_kernel function kernel_b0bf4341d7424ad48ecb7c7dc1e65052(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        for v41 = 1:v22
            v18[] += ifelse(!isequal(v0[v41],Inf),v1[v41],0.0)
        end
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v18[] / max(min(v4[],finch_size(v5,0)),1))))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v3,v1,v7,v8,v9,v10,v0,v11,v5,v12,v13,v14,v15,v21,v16,v17
    end
end)

# block kernel 49
# arguments: #active_result#2496 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2493 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#4789 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2445_prev#2479, ##D_reached#2446_new#2493, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2496, #bucket#2465, #delta#2443, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_fa058d9a251043168b389f98d3ed1e9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v38 = 1:v18
            if !isequal(v0[v38],false)
                v17 .= Inf
                for v39 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v38],0,Inf) + v1[Finch.follow(v39)] + v2[v39,v38])
                end
                if !isequal(v17[],Inf)
                    v16[v38] <<min>>= v17[]
                end
            end
        end
        return v3,v16,v2,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: #active_result#2496 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2445 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2446_new#2493 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2445_prev#2479, ##D_reached#2446_new#2493, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #active_result#2496, #bucket#2465, #delta#2443, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1bd8934565eb4df4bda2c6219b260218(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v18
            if !isequal(v1[v37],Inf)
                for v38 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v38)],0,Inf) + v1[v37] + v2[v38,v37]),Inf)
                        v16[v38] <<min>>= (ifelse(v0[Finch.follow(v38)],0,Inf) + v1[v37] + v2[v38,v37])
                    end
                end
            end
        end
        return v3,v16,v4,v5,v6,v7,v8,v9,v10,v2,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: #active_result#2496 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2446_new#2493 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#2465 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2444 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2445_prev#2479 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2454_T#2542 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2454_degree#2546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2454_nonfill#2495 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2451_T#2527 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2451_degree#2530 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2451_nonfill#2490 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2454 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2451 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2446_merged#2494 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#2466 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2445_prev#2479, ##G_H#2454_T#2542, ##G_H#2454_degree#2546, ##G_H#2454_nonfill#2495, ##G_L#2451_T#2527, ##G_L#2451_degree#2530, ##G_L#2451_nonfill#2490, #D_reached#2446, #G_H#2454, #G_L#2451, #bucket#2465, #condition#2471, #delta#2443, #start#2444, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v22 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_b4a8bc353b7c443880894c3c3cd89ec2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v22,v38)
        v16 .= Inf
        for v39 = 1:v19
            if !isequal(ifelse(v0[v39],v1[v39],v2[v39]),Inf)
                v16[v39] <<Finch.initwrite(Inf)>>= ifelse(v0[v39],v1[v39],v2[v39])
            end
        end
        for v40 = 1:v38
            v3[v40] <<min>>= v16[v40]
        end
        v4[] += 1
        v17 .= 0
        for v41 = 1:v22
            v17[] += Finch.and((v3[v41] >= (v5[] + (v4[] * v6[]))),!isequal(v3[v41],Inf))
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v7,v8,v9,v10,v11,v12,v13,v16,v14,v15,v4,v18,v6,v5,v3
    end
end)

# block kernel 52
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2577 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2577, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_00b5b4fcbfde4aa481939d91e615631b(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2575 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2575, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_130c5930d579495ba902983df43491a4(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 54
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#2481, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_d10e3bd9414f4127ae2cb5598e5d33af(v0,v1,v2,v3,v4,v6,v8)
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
        return v2,v0,v1
    end
end)

# block kernel 55
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2570 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2571 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2481, #init_arg#2570, #init_arg#2571, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f6a7194161364c78a3c1f8c30a93e86a(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v3,v4,v2,v0
    end
end)

# block kernel 56
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2550_staged#5005 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#2481, #G_T#2550, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = 1
        v6 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_eb3b2e68a3c94f4fac8bf4b482832b6b(v0,v1,v2,v3,v4,v5,v6,v11,v12)
        v4 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                if !isequal(v0[v14,v13],Inf)
                    v4[v13,v14] <<Finch.initwrite(Inf)>>= v0[v14,v13]
                end
            end
        end
        v3 .= Inf
        for v15 = 1:v11
            for v16 = 1:v12
                if !isequal(v4[v16,v15],Inf)
                    v3[v16,v15] <<Finch.initwrite(Inf)>>= v4[v16,v15]
                end
            end
        end
        return v1,v3,v2,v0
    end
end)

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2574 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2481, #G_T#2550, #G_degree#2553, #init_arg#2574, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_428ca7becd2f425996af0e51d193ed97(v0,v1,v2,v3,v4,v5)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v5,v0,v4
    end
end)

# block kernel 58
# arguments: #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2481, #G_T#2550, #G_degree#2553, #changed#2572, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5fe33e8350f14d0d9cf74524acbf3fbc(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 59
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2573 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#2481, #D_prev#2573, #G_T#2550, #G_degree#2553, #active#2482, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
        v8 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c19227dd5e404b909746b52236a1774d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v15)
        v5 .= Inf
        for v16 = 1:v7
            v5[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v6 .= Inf
        for v17 = 1:v8
            if !isequal(ifelse(!isequal(v1[v17],v0[v17]),v0[v17],Inf),Inf)
                v6[v17] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v17],v0[v17]),v0[v17],Inf)
            end
        end
        for v18 = 1:v15
            if !isequal(v6[v18],Inf)
                v1[v18] := v0[v18]
            end
        end
        return v1,v5,v2,v3,v6,v0,v4
    end
end)

# block kernel 60
# arguments: #active#2482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2482_stored#2551 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2573 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2554 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2555 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2556 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2481, #D_prev#2573, #G_T#2550, #G_degree#2553, #active#2482, #push_pull_condition#2556, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
    Finch.@finch_kernel function kernel_33afe83b4c1141188f68ffb41c877d2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v8 .= 0.0
        for v21 = 1:v12
            v8[] += ifelse(!isequal(v0[v21],Inf),v1[v21],0.0)
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v8[] / max(min(v3[],finch_size(v4,0)),1)))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v9[] <= v10[])
        return v5,v6,v2,v1,v0,v11,v7,v4
    end
end)

# block kernel 61
# arguments: #active#2482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2573 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#5126 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_prev#2481, #D_prev#2573, #G_T#2550, #G_degree#2553, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.ShortCircuitScalar{Inf, Float64}()
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_c3b0249b5438417a8e4059f327cc0431(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= Inf
        for v19 = 1:v10
            v8 .= Inf
            for v20 = 1:v9
                v8[] <<min>>= (v0[Finch.follow(v20)] + v1[v20,v19])
            end
            v7[v19] <<min>>= v8[]
        end
        return v2,v3,v1,v4,v5,v7,v6
    end
end)

# block kernel 62
# arguments: #active#2482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2573 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#2481, #D_prev#2573, #G_T#2550, #G_degree#2553, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_d41cc785cd9b45efba3b2f37910323e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v7 .= Inf
        for v18 = 1:v8
            if !isequal(v0[v18],Inf)
                for v19 = 1:v10
                    v7[v19] <<min>>= (v0[v18] + v1[v19,v18])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2573 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2481 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2481, #G_T#2550, #G_degree#2553, #changed#2572, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_e8c00d1e65b24907a297696099a63566(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v17 = 1:v9
            v0[v17] <<min>>= v1[v17]
        end
        v7 .= false
        for v18 = 1:v8
            v7[] |= !isequal(v0[v18],v2[v18])
        end
        return v3,v4,v5,v7,v0,v6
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
    local _init_arg_2441, D, _ok_2473, _condition_2474, _total_2447, _count_2448, _delta_2443, _start_2444, _ok_2457, _condition_2472, _bucket_2458, _remaining_2459, _condition_2464, __G_T_2504_found_2557, _G_T_2504, _init_arg_2558, _init_arg_2559, __G_T_2504_staged_2701, _G_degree_2507, _G_nonfill_2485, _lo_2461, _hi_2462, _D_frontier_2445, _count_2460, _condition_2463, __D_frontier_2445_prev_2475, __D_frontier_2445_stored_2505, _push_pull_degree_sum_2506, _push_pull_cost_2508, _push_pull_cost_2509, _push_pull_condition_2510, _D_reached_2446, _short_circuit_2903, _active_2476, _active_result_2486, __active_result_2486_stored_2512, __D_frontier_2445_stored_2513, _push_pull_degree_sum_2514, _push_pull_cost_2516, _push_pull_cost_2517, _push_pull_condition_2518, __D_reached_2446_new_2483, _short_circuit_3128, __D_reached_2446_merged_2484, _G_L_2451, _G_H_2454, _bucket_2465, _remaining_2466, _condition_2471, _lo_2468, _hi_2469, _count_2467, _condition_2470, __D_frontier_2445_prev_2477, ___G_L_2451_T_2519_found_2560, __G_L_2451_T_2519, _init_arg_2561, _init_arg_2562, ___G_L_2451_T_2519_staged_3416, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _active_2478, _active_result_2500, __active_result_2500_stored_2520, __D_frontier_2445_stored_2521, _push_pull_degree_sum_2522, _push_pull_cost_2524, _push_pull_cost_2525, _push_pull_condition_2526, __D_reached_2446_new_2497, _short_circuit_3614, __D_reached_2446_merged_2498, __D_frontier_2445_prev_2479, ___G_L_2451_T_2527_found_2563, __G_L_2451_T_2527, _init_arg_2564, _init_arg_2565, ___G_L_2451_T_2527_staged_3802, __G_L_2451_degree_2530, ___G_H_2454_T_2542_found_2566, __G_H_2454_T_2542, _init_arg_2567, _init_arg_2568, ___G_H_2454_T_2542_staged_3876, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_nonfill_2490, __D_frontier_2445_stored_2528, _push_pull_degree_sum_2529, _push_pull_cost_2531, _push_pull_cost_2532, _push_pull_condition_2533, _short_circuit_4209, _active_result_2491, __active_result_2491_stored_2535, __D_frontier_2445_stored_2536, _push_pull_degree_sum_2537, _push_pull_cost_2539, _push_pull_cost_2540, _push_pull_condition_2541, __D_reached_2446_new_2488, _short_circuit_4524, __D_reached_2446_merged_2489, _active_2480, _active_result_2496, __active_result_2496_stored_2543, __D_frontier_2445_stored_2544, _push_pull_degree_sum_2545, _push_pull_cost_2547, _push_pull_cost_2548, _push_pull_condition_2549, __D_reached_2446_new_2493, _short_circuit_4789, __D_reached_2446_merged_2494, _init_arg_2577, _changed_2575, _D_prev_2481, D_new, __G_T_2550_found_2569, _G_T_2550, _init_arg_2570, _init_arg_2571, __G_T_2550_staged_5005, _G_degree_2553, _init_arg_2574, _changed_2572, _D_prev_2573, _active_2482, __active_2482_stored_2551, _push_pull_degree_sum_2552, _push_pull_cost_2554, _push_pull_cost_2555, _push_pull_condition_2556, _short_circuit_5126
    glam_args = (G, source, )
    _init_arg_2441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2441, G, source, ) = kernel_2bb33a9afd5a4e9ebefa8913aa17a9e9(G, source, _init_arg_2441)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_2441[]))), Int(_init_arg_2441[])))
    _init_arg_2441 = glam_release!(_init_arg_2441, glam_args)
    _ok_2473 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2474 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2474, D, G, ) = kernel_8034deb97750420ea10efb635d569a18(D, source, G, _ok_2473, _condition_2474, finch_size(G, 0), finch_size(G, 1))
    _ok_2473 = glam_release!(_ok_2473, glam_args)
    if _condition_2474[]
        _condition_2474 = glam_release!(_condition_2474, glam_args)
        _total_2447 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2448 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_2444 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_2457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_2472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_2472, _delta_2443, _start_2444, D, G, ) = kernel_5b8e93058cbd45179dc5b97e307799e1(G, D, _total_2447, _count_2448, _delta_2443, _start_2444, _ok_2457, _condition_2472, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_2448 = glam_release!(_count_2448, glam_args)
        _ok_2457 = glam_release!(_ok_2457, glam_args)
        _total_2447 = glam_release!(_total_2447, glam_args)
        if _condition_2472[]
            _condition_2472 = glam_release!(_condition_2472, glam_args)
            _bucket_2458 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_2459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_2458, _condition_2464, _delta_2443, _start_2444, D, G, ) = kernel_227d03d2d62145a687b85e5fb5448c03(_delta_2443, _start_2444, D, G, _bucket_2458, _remaining_2459, _condition_2464)
            _remaining_2459 = glam_release!(_remaining_2459, glam_args)
            __G_T_2504_found_2557 = glam_has_transpose(G, (1, 0,))
            if __G_T_2504_found_2557[]
                __G_T_2504_found_2557 = glam_release!(__G_T_2504_found_2557, glam_args)
                _G_T_2504 = glam_transpose(G, (1, 0,))
            else
                __G_T_2504_found_2557 = glam_release!(__G_T_2504_found_2557, glam_args)
                _init_arg_2558 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _init_arg_2559 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_bucket_2458, _condition_2464, _delta_2443, _init_arg_2558, _init_arg_2559, _start_2444, D, G, ) = kernel_779db730883b4628af5e69e68fe12d48(G, _bucket_2458, _condition_2464, _delta_2443, _start_2444, D, _init_arg_2558, _init_arg_2559)
                _init_arg_2558 = glam_release!(_init_arg_2558, glam_args)
                _init_arg_2559 = glam_release!(_init_arg_2559, glam_args)
                _G_T_2504 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_2504_staged_2701 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_2504, _bucket_2458, _condition_2464, _delta_2443, _start_2444, D, G, ) = kernel_08f5bac8cafe46c49d5fed71203df96b(G, _bucket_2458, _condition_2464, _delta_2443, _start_2444, D, _G_T_2504, __G_T_2504_staged_2701, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2504_staged_2701, 0), finch_size(__G_T_2504_staged_2701, 1))
                __G_T_2504_staged_2701 = glam_release!(__G_T_2504_staged_2701, glam_args)
            end
            _G_degree_2507 = glam_out_degree(G)
            _G_nonfill_2485 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _condition_2464, _delta_2443, _start_2444, D, G, ) = kernel_396c226b273f437c9376a61034bfa21b(G, _G_T_2504, _G_degree_2507, _bucket_2458, _condition_2464, _delta_2443, _start_2444, D, _G_nonfill_2485, finch_size(G, 0), finch_size(G, 1))
            while _condition_2464[]
                _condition_2464 = glam_release!(_condition_2464, glam_args)
                _lo_2461 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2462 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_2460 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_2445, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _condition_2463, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_840e0ef5ff4b4db292e6593292f6f845(_start_2444, _bucket_2458, _delta_2443, D, _G_T_2504, _G_degree_2507, _G_nonfill_2485, G, _lo_2461, _hi_2462, _D_frontier_2445, _count_2460, _condition_2463, finch_size(D, 0), finch_size(_D_frontier_2445, 0))
                _count_2460 = glam_release!(_count_2460, glam_args)
                while _condition_2463[]
                    _condition_2463 = glam_release!(_condition_2463, glam_args)
                    __D_frontier_2445_prev_2475 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2445, 0), ))
                    (__D_frontier_2445_prev_2475, _D_frontier_2445, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_7628c93dccea433da2c0bfd614a03c10(_D_frontier_2445, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, __D_frontier_2445_prev_2475, finch_size(_D_frontier_2445, 0))
                    __D_frontier_2445_stored_2505 = glam_stored(_D_frontier_2445)
                    _push_pull_degree_sum_2506 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2508 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_2509 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2445_prev_2475, _D_frontier_2445, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _push_pull_condition_2510, _start_2444, D, G, ) = kernel_70a6788b92b8445aa6d032c317f82f9c(_D_frontier_2445, _G_degree_2507, _G_T_2504, __D_frontier_2445_stored_2505, G, __D_frontier_2445_prev_2475, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, _push_pull_degree_sum_2506, _push_pull_cost_2508, _push_pull_cost_2509, _push_pull_condition_2510, finch_size(_D_frontier_2445, 0))
                    __D_frontier_2445_stored_2505 = glam_release!(__D_frontier_2445_stored_2505, glam_args)
                    _push_pull_cost_2508 = glam_release!(_push_pull_cost_2508, glam_args)
                    _push_pull_cost_2509 = glam_release!(_push_pull_cost_2509, glam_args)
                    _push_pull_degree_sum_2506 = glam_release!(_push_pull_degree_sum_2506, glam_args)
                    if _push_pull_condition_2510[]
                        _push_pull_condition_2510 = glam_release!(_push_pull_condition_2510, glam_args)
                        _D_reached_2446 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_T_2504, 0), ))
                        _short_circuit_2903 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2445_prev_2475, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_c458b125a8094f849887a820eaa70acd(_D_frontier_2445, _G_T_2504, __D_frontier_2445_prev_2475, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, _D_reached_2446, _short_circuit_2903, finch_size(_D_frontier_2445, 0), finch_size(_G_T_2504, 0))
                        _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                        _short_circuit_2903 = glam_release!(_short_circuit_2903, glam_args)
                    else
                        _push_pull_condition_2510 = glam_release!(_push_pull_condition_2510, glam_args)
                        _D_reached_2446 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                        (__D_frontier_2445_prev_2475, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_d99f634a8c8e4784934833d6063507b8(_D_frontier_2445, G, __D_frontier_2445_prev_2475, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, _D_reached_2446, finch_size(_D_frontier_2445, 0), finch_size(G, 1))
                        _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                    end
                    _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_2446, 0), ))
                    _count_2460 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2445_prev_2475, _D_frontier_2445, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _condition_2463, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_3a82f03a915e45ab8769548e8cbf09ec(_D_reached_2446, _lo_2461, _hi_2462, D, __D_frontier_2445_prev_2475, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _start_2444, G, _D_frontier_2445, _count_2460, _condition_2463, finch_size(_D_reached_2446, 0), finch_size(_D_frontier_2445, 0))
                    _count_2460 = glam_release!(_count_2460, glam_args)
                    while _condition_2463[]
                        _condition_2463 = glam_release!(_condition_2463, glam_args)
                        _active_2476 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2445_prev_2475, 0), ))
                        _active_result_2486 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_G_nonfill_2485, 1), ))
                        (__D_frontier_2445_prev_2475, _D_frontier_2445, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _active_result_2486, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_7ae322b70ea44b85a73b872e5f03c187(__D_frontier_2445_prev_2475, _D_frontier_2445, _G_nonfill_2485, _D_reached_2446, _G_T_2504, _G_degree_2507, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, _active_2476, _active_result_2486, finch_size(__D_frontier_2445_prev_2475, 0), finch_size(_G_nonfill_2485, 1), finch_size(_active_2476, 0))
                        _active_2476 = glam_release!(_active_2476, glam_args)
                        __active_result_2486_stored_2512 = glam_stored(_active_result_2486)
                        __D_frontier_2445_stored_2513 = glam_stored(_D_frontier_2445)
                        _push_pull_degree_sum_2514 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2516 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_2517 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2518 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2445_prev_2475, _D_frontier_2445, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _active_result_2486, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _push_pull_condition_2518, _start_2444, D, G, ) = kernel_a473f547f2504fe684647a8a10b86986(_D_frontier_2445, _G_degree_2507, __active_result_2486_stored_2512, _G_T_2504, __D_frontier_2445_stored_2513, G, __D_frontier_2445_prev_2475, _D_reached_2446, _G_nonfill_2485, _active_result_2486, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, _push_pull_degree_sum_2514, _push_pull_cost_2516, _push_pull_cost_2517, _push_pull_condition_2518, finch_size(_D_frontier_2445, 0))
                        __D_frontier_2445_stored_2513 = glam_release!(__D_frontier_2445_stored_2513, glam_args)
                        __active_result_2486_stored_2512 = glam_release!(__active_result_2486_stored_2512, glam_args)
                        _push_pull_cost_2516 = glam_release!(_push_pull_cost_2516, glam_args)
                        _push_pull_cost_2517 = glam_release!(_push_pull_cost_2517, glam_args)
                        _push_pull_degree_sum_2514 = glam_release!(_push_pull_degree_sum_2514, glam_args)
                        if _push_pull_condition_2518[]
                            _push_pull_condition_2518 = glam_release!(_push_pull_condition_2518, glam_args)
                            __D_reached_2446_new_2483 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2486, 0), ))
                            _short_circuit_3128 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2445_prev_2475, __D_reached_2446_new_2483, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _active_result_2486, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_35f40adbda524c1fa514e2ec71c7bb42(_active_result_2486, _D_frontier_2445, _G_T_2504, __D_frontier_2445_prev_2475, _D_reached_2446, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, __D_reached_2446_new_2483, _short_circuit_3128, finch_size(_active_result_2486, 0), finch_size(_D_frontier_2445, 0))
                            _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                            _short_circuit_3128 = glam_release!(_short_circuit_3128, glam_args)
                        else
                            _push_pull_condition_2518 = glam_release!(_push_pull_condition_2518, glam_args)
                            __D_reached_2446_new_2483 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2486, 0), ))
                            (__D_frontier_2445_prev_2475, __D_reached_2446_new_2483, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _active_result_2486, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_306948f8d1ee4ce5a7d9d805e4b6b6ae(_active_result_2486, _D_frontier_2445, G, __D_frontier_2445_prev_2475, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, __D_reached_2446_new_2483, finch_size(_active_result_2486, 0), finch_size(_D_frontier_2445, 0))
                            _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                        end
                        __D_reached_2446_merged_2484 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2486, 0), ))
                        _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2486, 0), ))
                        _count_2460 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2446, glam_args)
                        (__D_frontier_2445_prev_2475, _D_frontier_2445, _D_reached_2446, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _condition_2463, _delta_2443, _hi_2462, _lo_2461, _start_2444, D, G, ) = kernel_82bbd43fb8f44112bbc5e194ddb40b93(_active_result_2486, __D_reached_2446_new_2483, _D_reached_2446, _lo_2461, _hi_2462, D, __D_frontier_2445_prev_2475, _G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _delta_2443, _start_2444, G, __D_reached_2446_merged_2484, _D_frontier_2445, _count_2460, _condition_2463, finch_size(_active_result_2486, 0), finch_size(__D_reached_2446_merged_2484, 0), finch_size(_D_frontier_2445, 0))
                        __D_reached_2446_new_2483 = glam_release!(__D_reached_2446_new_2483, glam_args)
                        _active_result_2486 = glam_release!(_active_result_2486, glam_args)
                        _count_2460 = glam_release!(_count_2460, glam_args)
                    end
                    _condition_2463 = glam_release!(_condition_2463, glam_args)
                    break
                end
                _condition_2463 = glam_release!(_condition_2463, glam_args)
                _remaining_2459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_T_2504, _G_degree_2507, _G_nonfill_2485, _bucket_2458, _condition_2464, _delta_2443, _start_2444, D, G, ) = kernel_a200ba0867ee4ded8b6c161326840d30(_bucket_2458, D, _start_2444, _delta_2443, _G_T_2504, _G_degree_2507, _G_nonfill_2485, G, _remaining_2459, _condition_2464, finch_size(D, 0))
                _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                _hi_2462 = glam_release!(_hi_2462, glam_args)
                _lo_2461 = glam_release!(_lo_2461, glam_args)
                _remaining_2459 = glam_release!(_remaining_2459, glam_args)
            end
            _condition_2464 = glam_release!(_condition_2464, glam_args)
            _G_T_2504 = glam_release!(_G_T_2504, glam_args)
            _G_degree_2507 = glam_release!(_G_degree_2507, glam_args)
            _G_nonfill_2485 = glam_release!(_G_nonfill_2485, glam_args)
            _bucket_2458 = glam_release!(_bucket_2458, glam_args)
            _delta_2443 = glam_release!(_delta_2443, glam_args)
            _start_2444 = glam_release!(_start_2444, glam_args)
        else
            _condition_2472 = glam_release!(_condition_2472, glam_args)
            _G_L_2451 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_2454 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_2465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_2466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, ) = kernel_3d666bf02dc04f1bb15bc6a7c0c69d16(_delta_2443, G, _start_2444, D, _G_L_2451, _G_H_2454, _bucket_2465, _remaining_2466, _condition_2471, finch_size(G, 0), finch_size(G, 1))
            _remaining_2466 = glam_release!(_remaining_2466, glam_args)
            while _condition_2471[]
                _condition_2471 = glam_release!(_condition_2471, glam_args)
                _lo_2468 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2469 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_2467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_2445, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_a04380cdb8cb41dbaccddea7fbd4e2d5(_start_2444, _bucket_2465, _delta_2443, D, _G_H_2454, _G_L_2451, _lo_2468, _hi_2469, _D_frontier_2445, _count_2467, _condition_2470, finch_size(D, 0), finch_size(_D_frontier_2445, 0))
                _count_2467 = glam_release!(_count_2467, glam_args)
                while _condition_2470[]
                    _condition_2470 = glam_release!(_condition_2470, glam_args)
                    __D_frontier_2445_prev_2477 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2445, 0), ))
                    _D_reached_2446 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2445, 0), ))
                    _count_2467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_2445_prev_2477, _D_frontier_2445 = _D_frontier_2445, __D_frontier_2445_prev_2477
                    (__D_frontier_2445_prev_2477, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_a1525819c77540d897f9b81637c6753b(_D_frontier_2445, _G_L_2451, _lo_2468, _hi_2469, D, _G_H_2454, _bucket_2465, _delta_2443, _start_2444, __D_frontier_2445_prev_2477, _D_reached_2446, _count_2467, _condition_2470, finch_size(_D_frontier_2445, 0), finch_size(_G_L_2451, 1), finch_size(__D_frontier_2445_prev_2477, 0), finch_size(_D_reached_2446, 0))
                    _count_2467 = glam_release!(_count_2467, glam_args)
                    ___G_L_2451_T_2519_found_2560 = glam_has_transpose(_G_L_2451, (1, 0,))
                    if ___G_L_2451_T_2519_found_2560[]
                        ___G_L_2451_T_2519_found_2560 = glam_release!(___G_L_2451_T_2519_found_2560, glam_args)
                        __G_L_2451_T_2519 = glam_transpose(_G_L_2451, (1, 0,))
                    else
                        ___G_L_2451_T_2519_found_2560 = glam_release!(___G_L_2451_T_2519_found_2560, glam_args)
                        _init_arg_2561 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _init_arg_2562 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__D_frontier_2445_prev_2477, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _init_arg_2561, _init_arg_2562, _lo_2468, _start_2444, D, ) = kernel_39d2e0a6d4214bff8ad9039b6442b5d7(_G_L_2451, __D_frontier_2445_prev_2477, _D_frontier_2445, _D_reached_2446, _G_H_2454, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _init_arg_2561, _init_arg_2562)
                        _init_arg_2561 = glam_release!(_init_arg_2561, glam_args)
                        _init_arg_2562 = glam_release!(_init_arg_2562, glam_args)
                        __G_L_2451_T_2519 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_2451, 1), finch_size(_G_L_2451, 0), ))
                        ___G_L_2451_T_2519_staged_3416 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2451, 1), finch_size(_G_L_2451, 0), ))
                        (__D_frontier_2445_prev_2477, __G_L_2451_T_2519, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_763b341428f34a90914b45f14cf78894(_G_L_2451, __D_frontier_2445_prev_2477, _D_frontier_2445, _D_reached_2446, _G_H_2454, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __G_L_2451_T_2519, ___G_L_2451_T_2519_staged_3416, finch_size(_G_L_2451, 0), finch_size(_G_L_2451, 1), finch_size(___G_L_2451_T_2519_staged_3416, 0), finch_size(___G_L_2451_T_2519_staged_3416, 1))
                        ___G_L_2451_T_2519_staged_3416 = glam_release!(___G_L_2451_T_2519_staged_3416, glam_args)
                    end
                    __G_L_2451_degree_2523 = glam_out_degree(_G_L_2451)
                    __G_L_2451_nonfill_2499 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_2451, 0), finch_size(_G_L_2451, 1), ))
                    (__D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_615642ff482c44488d5660c16961ed5f(_G_L_2451, __D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, _D_frontier_2445, _D_reached_2446, _G_H_2454, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __G_L_2451_nonfill_2499, finch_size(_G_L_2451, 0), finch_size(_G_L_2451, 1))
                    while _condition_2470[]
                        _condition_2470 = glam_release!(_condition_2470, glam_args)
                        _active_2478 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2445_prev_2477, 0), ))
                        _active_result_2500 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_2451_nonfill_2499, 1), ))
                        (__D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2500, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_21560a9b35cb4aa1950978fa99fc1f4a(__D_frontier_2445_prev_2477, _D_frontier_2445, __G_L_2451_nonfill_2499, __G_L_2451_T_2519, __G_L_2451_degree_2523, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _active_2478, _active_result_2500, finch_size(__D_frontier_2445_prev_2477, 0), finch_size(__G_L_2451_nonfill_2499, 1), finch_size(_active_2478, 0))
                        _active_2478 = glam_release!(_active_2478, glam_args)
                        __active_result_2500_stored_2520 = glam_stored(_active_result_2500)
                        __D_frontier_2445_stored_2521 = glam_stored(_D_frontier_2445)
                        _push_pull_degree_sum_2522 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2524 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_2525 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2526 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2500, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _push_pull_condition_2526, _start_2444, D, ) = kernel_aa01051c5a534a4ab577df2e92e5f75e(_D_frontier_2445, __G_L_2451_degree_2523, __active_result_2500_stored_2520, __G_L_2451_T_2519, __D_frontier_2445_stored_2521, _G_L_2451, __D_frontier_2445_prev_2477, __G_L_2451_nonfill_2499, _D_reached_2446, _G_H_2454, _active_result_2500, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _push_pull_degree_sum_2522, _push_pull_cost_2524, _push_pull_cost_2525, _push_pull_condition_2526, finch_size(_D_frontier_2445, 0))
                        __D_frontier_2445_stored_2521 = glam_release!(__D_frontier_2445_stored_2521, glam_args)
                        __active_result_2500_stored_2520 = glam_release!(__active_result_2500_stored_2520, glam_args)
                        _push_pull_cost_2524 = glam_release!(_push_pull_cost_2524, glam_args)
                        _push_pull_cost_2525 = glam_release!(_push_pull_cost_2525, glam_args)
                        _push_pull_degree_sum_2522 = glam_release!(_push_pull_degree_sum_2522, glam_args)
                        if _push_pull_condition_2526[]
                            _push_pull_condition_2526 = glam_release!(_push_pull_condition_2526, glam_args)
                            __D_reached_2446_new_2497 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2500, 0), ))
                            _short_circuit_3614 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2445_prev_2477, __D_reached_2446_new_2497, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2500, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_2d422dcea04c4b81bd7ec5007f2c14d2(_active_result_2500, _D_frontier_2445, __G_L_2451_T_2519, __D_frontier_2445_prev_2477, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __D_reached_2446_new_2497, _short_circuit_3614, finch_size(_active_result_2500, 0), finch_size(_D_frontier_2445, 0))
                            _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                            _short_circuit_3614 = glam_release!(_short_circuit_3614, glam_args)
                        else
                            _push_pull_condition_2526 = glam_release!(_push_pull_condition_2526, glam_args)
                            __D_reached_2446_new_2497 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2500, 0), ))
                            (__D_frontier_2445_prev_2477, __D_reached_2446_new_2497, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2500, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_4a6cd0c4bb114bca872f31741905fdcb(_active_result_2500, _D_frontier_2445, _G_L_2451, __D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_reached_2446, _G_H_2454, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __D_reached_2446_new_2497, finch_size(_active_result_2500, 0), finch_size(_D_frontier_2445, 0))
                            _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                        end
                        __D_reached_2446_merged_2498 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2500, 0), ))
                        _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2500, 0), ))
                        _count_2467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2446, glam_args)
                        (__D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_d994e536b36840458a6f61661e6980f5(_active_result_2500, __D_reached_2446_new_2497, _D_reached_2446, _lo_2468, _hi_2469, D, __D_frontier_2445_prev_2477, __G_L_2451_T_2519, __G_L_2451_degree_2523, __G_L_2451_nonfill_2499, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _start_2444, __D_reached_2446_merged_2498, _D_frontier_2445, _count_2467, _condition_2470, finch_size(_active_result_2500, 0), finch_size(__D_reached_2446_merged_2498, 0), finch_size(_D_frontier_2445, 0))
                        __D_reached_2446_new_2497 = glam_release!(__D_reached_2446_new_2497, glam_args)
                        _active_result_2500 = glam_release!(_active_result_2500, glam_args)
                        _count_2467 = glam_release!(_count_2467, glam_args)
                    end
                    _condition_2470 = glam_release!(_condition_2470, glam_args)
                    break
                end
                _condition_2470 = glam_release!(_condition_2470, glam_args)
                _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _D_reached_2446 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _remaining_2466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2445_prev_2479, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, ) = kernel_8413b18bb5ff41bf85d7b2515e7e6d11(D, _lo_2468, _hi_2469, _G_H_2454, _bucket_2465, _start_2444, _delta_2443, _G_L_2451, _D_frontier_2445, _D_reached_2446, _remaining_2466, _condition_2471, finch_size(D, 0), finch_size(_G_H_2454, 1), finch_size(_D_frontier_2445, 0), finch_size(_D_reached_2446, 0))
                _hi_2469 = glam_release!(_hi_2469, glam_args)
                _lo_2468 = glam_release!(_lo_2468, glam_args)
                _remaining_2466 = glam_release!(_remaining_2466, glam_args)
                ___G_L_2451_T_2527_found_2563 = glam_has_transpose(_G_L_2451, (1, 0,))
                if ___G_L_2451_T_2527_found_2563[]
                    ___G_L_2451_T_2527_found_2563 = glam_release!(___G_L_2451_T_2527_found_2563, glam_args)
                    __G_L_2451_T_2527 = glam_transpose(_G_L_2451, (1, 0,))
                else
                    ___G_L_2451_T_2527_found_2563 = glam_release!(___G_L_2451_T_2527_found_2563, glam_args)
                    _init_arg_2564 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _init_arg_2565 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_frontier_2445_prev_2479, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _init_arg_2564, _init_arg_2565, _start_2444, D, ) = kernel_f25359775af84331986f695a599a1296(_G_L_2451, __D_frontier_2445_prev_2479, _D_reached_2446, _G_H_2454, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, _init_arg_2564, _init_arg_2565)
                    _init_arg_2564 = glam_release!(_init_arg_2564, glam_args)
                    _init_arg_2565 = glam_release!(_init_arg_2565, glam_args)
                    __G_L_2451_T_2527 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_2451, 1), finch_size(_G_L_2451, 0), ))
                    ___G_L_2451_T_2527_staged_3802 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2451, 1), finch_size(_G_L_2451, 0), ))
                    (__D_frontier_2445_prev_2479, __G_L_2451_T_2527, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, ) = kernel_ee30e3f2fb184ca8b2162042b36e1846(_G_L_2451, __D_frontier_2445_prev_2479, _D_reached_2446, _G_H_2454, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, __G_L_2451_T_2527, ___G_L_2451_T_2527_staged_3802, finch_size(_G_L_2451, 0), finch_size(_G_L_2451, 1), finch_size(___G_L_2451_T_2527_staged_3802, 0), finch_size(___G_L_2451_T_2527_staged_3802, 1))
                    ___G_L_2451_T_2527_staged_3802 = glam_release!(___G_L_2451_T_2527_staged_3802, glam_args)
                end
                __G_L_2451_degree_2530 = glam_out_degree(_G_L_2451)
                ___G_H_2454_T_2542_found_2566 = glam_has_transpose(_G_H_2454, (1, 0,))
                if ___G_H_2454_T_2542_found_2566[]
                    ___G_H_2454_T_2542_found_2566 = glam_release!(___G_H_2454_T_2542_found_2566, glam_args)
                    __G_H_2454_T_2542 = glam_transpose(_G_H_2454, (1, 0,))
                else
                    ___G_H_2454_T_2542_found_2566 = glam_release!(___G_H_2454_T_2542_found_2566, glam_args)
                    _init_arg_2567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _init_arg_2568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_frontier_2445_prev_2479, __G_L_2451_T_2527, __G_L_2451_degree_2530, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _init_arg_2567, _init_arg_2568, _start_2444, D, ) = kernel_80a51ea0f6fd4fa78dbb7b6d447ecd1c(_G_H_2454, __D_frontier_2445_prev_2479, __G_L_2451_T_2527, __G_L_2451_degree_2530, _D_reached_2446, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, _init_arg_2567, _init_arg_2568)
                    _init_arg_2567 = glam_release!(_init_arg_2567, glam_args)
                    _init_arg_2568 = glam_release!(_init_arg_2568, glam_args)
                    __G_H_2454_T_2542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_2454, 1), finch_size(_G_H_2454, 0), ))
                    ___G_H_2454_T_2542_staged_3876 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_2454, 1), finch_size(_G_H_2454, 0), ))
                    (__D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_L_2451_T_2527, __G_L_2451_degree_2530, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, ) = kernel_6f005694fe9241c08a95c23999463bbe(_G_H_2454, __D_frontier_2445_prev_2479, __G_L_2451_T_2527, __G_L_2451_degree_2530, _D_reached_2446, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, __G_H_2454_T_2542, ___G_H_2454_T_2542_staged_3876, finch_size(_G_H_2454, 0), finch_size(_G_H_2454, 1), finch_size(___G_H_2454_T_2542_staged_3876, 0), finch_size(___G_H_2454_T_2542_staged_3876, 1))
                    ___G_H_2454_T_2542_staged_3876 = glam_release!(___G_H_2454_T_2542_staged_3876, glam_args)
                end
                __G_H_2454_degree_2546 = glam_out_degree(_G_H_2454)
                __G_H_2454_nonfill_2495 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_H_2454, 0), finch_size(_G_H_2454, 1), ))
                __G_L_2451_nonfill_2490 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_2451, 0), finch_size(_G_L_2451, 1), ))
                (__D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, ) = kernel_842e435a173448d7b40782adec1f7952(_G_H_2454, _G_L_2451, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_L_2451_T_2527, __G_L_2451_degree_2530, _D_reached_2446, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, __G_H_2454_nonfill_2495, __G_L_2451_nonfill_2490, finch_size(_G_H_2454, 0), finch_size(_G_H_2454, 1), finch_size(_G_L_2451, 0), finch_size(_G_L_2451, 1))
                while _condition_2471[]
                    _condition_2471 = glam_release!(_condition_2471, glam_args)
                    _lo_2468 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_2469 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _count_2467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_5a462c7e2dc746c0a1a4c2186a109182(_start_2444, _bucket_2465, _delta_2443, D, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _lo_2468, _hi_2469, _D_frontier_2445, _count_2467, _condition_2470, finch_size(D, 0), finch_size(_D_frontier_2445, 0))
                    _count_2467 = glam_release!(_count_2467, glam_args)
                    while _condition_2470[]
                        _condition_2470 = glam_release!(_condition_2470, glam_args)
                        __D_frontier_2445_prev_2477 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2445, 0), ))
                        (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_0c40a7cf19644c9a977eb21e1685f4b2(_D_frontier_2445, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __D_frontier_2445_prev_2477, finch_size(_D_frontier_2445, 0))
                        _D_reached_2446 = glam_release!(_D_reached_2446, glam_args)
                        __D_frontier_2445_stored_2528 = glam_stored(_D_frontier_2445)
                        _push_pull_degree_sum_2529 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2531 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_2532 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2533 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _push_pull_condition_2533, _start_2444, D, ) = kernel_7a6656be08534cddbf37fa85fa82ead9(_D_frontier_2445, __G_L_2451_degree_2530, __G_L_2451_T_2527, __D_frontier_2445_stored_2528, _G_L_2451, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_nonfill_2490, _G_H_2454, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _push_pull_degree_sum_2529, _push_pull_cost_2531, _push_pull_cost_2532, _push_pull_condition_2533, finch_size(_D_frontier_2445, 0))
                        __D_frontier_2445_stored_2528 = glam_release!(__D_frontier_2445_stored_2528, glam_args)
                        _push_pull_cost_2531 = glam_release!(_push_pull_cost_2531, glam_args)
                        _push_pull_cost_2532 = glam_release!(_push_pull_cost_2532, glam_args)
                        _push_pull_degree_sum_2529 = glam_release!(_push_pull_degree_sum_2529, glam_args)
                        if _push_pull_condition_2533[]
                            _push_pull_condition_2533 = glam_release!(_push_pull_condition_2533, glam_args)
                            _D_reached_2446 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__G_L_2451_T_2527, 0), ))
                            _short_circuit_4209 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_8af9c1d8c267451887b72bc48dc5f1f0(_D_frontier_2445, __G_L_2451_T_2527, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _D_reached_2446, _short_circuit_4209, finch_size(_D_frontier_2445, 0), finch_size(__G_L_2451_T_2527, 0))
                            _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                            _short_circuit_4209 = glam_release!(_short_circuit_4209, glam_args)
                        else
                            _push_pull_condition_2533 = glam_release!(_push_pull_condition_2533, glam_args)
                            _D_reached_2446 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_2451, 1), ))
                            (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_ae3cc5db2dfa4c0fa550ec3374777588(_D_frontier_2445, _G_L_2451, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _G_H_2454, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _D_reached_2446, finch_size(_D_frontier_2445, 0), finch_size(_G_L_2451, 1))
                            _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                        end
                        _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_2446, 0), ))
                        _count_2467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_6e40b349440444d29b9451557d944f5c(_D_reached_2446, _lo_2468, _hi_2469, D, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _start_2444, _D_frontier_2445, _count_2467, _condition_2470, finch_size(_D_reached_2446, 0), finch_size(_D_frontier_2445, 0))
                        _count_2467 = glam_release!(_count_2467, glam_args)
                        while _condition_2470[]
                            _condition_2470 = glam_release!(_condition_2470, glam_args)
                            _active_2478 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2445_prev_2477, 0), ))
                            _active_result_2491 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_2451_nonfill_2490, 1), ))
                            (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2491, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_c42d03cfbcee40c182935f8ada557710(__D_frontier_2445_prev_2477, _D_frontier_2445, __G_L_2451_nonfill_2490, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _active_2478, _active_result_2491, finch_size(__D_frontier_2445_prev_2477, 0), finch_size(__G_L_2451_nonfill_2490, 1), finch_size(_active_2478, 0))
                            _active_2478 = glam_release!(_active_2478, glam_args)
                            __active_result_2491_stored_2535 = glam_stored(_active_result_2491)
                            __D_frontier_2445_stored_2536 = glam_stored(_D_frontier_2445)
                            _push_pull_degree_sum_2537 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_2539 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _push_pull_cost_2540 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_2541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2491, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _push_pull_condition_2541, _start_2444, D, ) = kernel_0c0a19f897de4b068cc50951312d13f2(_D_frontier_2445, __G_L_2451_degree_2530, __active_result_2491_stored_2535, __G_L_2451_T_2527, __D_frontier_2445_stored_2536, _G_L_2451, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _active_result_2491, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, _push_pull_degree_sum_2537, _push_pull_cost_2539, _push_pull_cost_2540, _push_pull_condition_2541, finch_size(_D_frontier_2445, 0))
                            __D_frontier_2445_stored_2536 = glam_release!(__D_frontier_2445_stored_2536, glam_args)
                            __active_result_2491_stored_2535 = glam_release!(__active_result_2491_stored_2535, glam_args)
                            _push_pull_cost_2539 = glam_release!(_push_pull_cost_2539, glam_args)
                            _push_pull_cost_2540 = glam_release!(_push_pull_cost_2540, glam_args)
                            _push_pull_degree_sum_2537 = glam_release!(_push_pull_degree_sum_2537, glam_args)
                            if _push_pull_condition_2541[]
                                _push_pull_condition_2541 = glam_release!(_push_pull_condition_2541, glam_args)
                                __D_reached_2446_new_2488 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2491, 0), ))
                                _short_circuit_4524 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __D_reached_2446_new_2488, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2491, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_3ccc92e0d0d5453baed48db0ad97a268(_active_result_2491, _D_frontier_2445, __G_L_2451_T_2527, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __D_reached_2446_new_2488, _short_circuit_4524, finch_size(_active_result_2491, 0), finch_size(_D_frontier_2445, 0))
                                _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                                _short_circuit_4524 = glam_release!(_short_circuit_4524, glam_args)
                            else
                                _push_pull_condition_2541 = glam_release!(_push_pull_condition_2541, glam_args)
                                __D_reached_2446_new_2488 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2491, 0), ))
                                (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __D_reached_2446_new_2488, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2491, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_0949ee21fac6454eb57a9314a3c094e0(_active_result_2491, _D_frontier_2445, _G_L_2451, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _bucket_2465, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, __D_reached_2446_new_2488, finch_size(_active_result_2491, 0), finch_size(_D_frontier_2445, 0))
                                _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                            end
                            __D_reached_2446_merged_2489 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2491, 0), ))
                            _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2491, 0), ))
                            _count_2467 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_2470 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_2446, glam_args)
                            (__D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2470, _delta_2443, _hi_2469, _lo_2468, _start_2444, D, ) = kernel_ed8ec46f769a453c84ce30ac9ab6e40d(_active_result_2491, __D_reached_2446_new_2488, _D_reached_2446, _lo_2468, _hi_2469, D, __D_frontier_2445_prev_2477, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _start_2444, __D_reached_2446_merged_2489, _D_frontier_2445, _count_2467, _condition_2470, finch_size(_active_result_2491, 0), finch_size(__D_reached_2446_merged_2489, 0), finch_size(_D_frontier_2445, 0))
                            __D_reached_2446_new_2488 = glam_release!(__D_reached_2446_new_2488, glam_args)
                            _active_result_2491 = glam_release!(_active_result_2491, glam_args)
                            _count_2467 = glam_release!(_count_2467, glam_args)
                        end
                        _condition_2470 = glam_release!(_condition_2470, glam_args)
                        break
                    end
                    _condition_2470 = glam_release!(_condition_2470, glam_args)
                    _D_frontier_2445 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _active_2480 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
                    _active_result_2496 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_H_2454_nonfill_2495, 1), ))
                    (__D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2496, _bucket_2465, _delta_2443, _start_2444, D, ) = kernel_3ae82a1273a54ae5b33e9d48b1c9ac08(D, _lo_2468, _hi_2469, __D_frontier_2445_prev_2479, __G_H_2454_nonfill_2495, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _start_2444, _D_frontier_2445, _active_2480, _active_result_2496, finch_size(D, 0), finch_size(__D_frontier_2445_prev_2479, 0), finch_size(__G_H_2454_nonfill_2495, 1), finch_size(_active_2480, 0))
                    _active_2480 = glam_release!(_active_2480, glam_args)
                    _hi_2469 = glam_release!(_hi_2469, glam_args)
                    _lo_2468 = glam_release!(_lo_2468, glam_args)
                    __active_result_2496_stored_2543 = glam_stored(_active_result_2496)
                    __D_frontier_2445_stored_2544 = glam_stored(_D_frontier_2445)
                    _push_pull_degree_sum_2545 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2547 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_2548 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2549 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_frontier_2445, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2496, _bucket_2465, _delta_2443, _push_pull_condition_2549, _start_2444, D, ) = kernel_b0bf4341d7424ad48ecb7c7dc1e65052(_D_frontier_2445, __G_H_2454_degree_2546, __active_result_2496_stored_2543, __G_H_2454_T_2542, __D_frontier_2445_stored_2544, _G_H_2454, __D_frontier_2445_prev_2479, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_L_2451, _active_result_2496, _bucket_2465, _delta_2443, _start_2444, D, _push_pull_degree_sum_2545, _push_pull_cost_2547, _push_pull_cost_2548, _push_pull_condition_2549, finch_size(_D_frontier_2445, 0))
                    __D_frontier_2445_stored_2544 = glam_release!(__D_frontier_2445_stored_2544, glam_args)
                    __active_result_2496_stored_2543 = glam_release!(__active_result_2496_stored_2543, glam_args)
                    _push_pull_cost_2547 = glam_release!(_push_pull_cost_2547, glam_args)
                    _push_pull_cost_2548 = glam_release!(_push_pull_cost_2548, glam_args)
                    _push_pull_degree_sum_2545 = glam_release!(_push_pull_degree_sum_2545, glam_args)
                    if _push_pull_condition_2549[]
                        _push_pull_condition_2549 = glam_release!(_push_pull_condition_2549, glam_args)
                        __D_reached_2446_new_2493 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2496, 0), ))
                        _short_circuit_4789 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2445_prev_2479, __D_reached_2446_new_2493, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2496, _bucket_2465, _delta_2443, _start_2444, D, ) = kernel_fa058d9a251043168b389f98d3ed1e9e(_active_result_2496, _D_frontier_2445, __G_H_2454_T_2542, __D_frontier_2445_prev_2479, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _delta_2443, _start_2444, D, __D_reached_2446_new_2493, _short_circuit_4789, finch_size(_active_result_2496, 0), finch_size(_D_frontier_2445, 0))
                        _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                        _short_circuit_4789 = glam_release!(_short_circuit_4789, glam_args)
                    else
                        _push_pull_condition_2549 = glam_release!(_push_pull_condition_2549, glam_args)
                        __D_reached_2446_new_2493 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2496, 0), ))
                        (__D_frontier_2445_prev_2479, __D_reached_2446_new_2493, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _active_result_2496, _bucket_2465, _delta_2443, _start_2444, D, ) = kernel_1bd8934565eb4df4bda2c6219b260218(_active_result_2496, _D_frontier_2445, _G_H_2454, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_L_2451, _bucket_2465, _delta_2443, _start_2444, D, __D_reached_2446_new_2493, finch_size(_active_result_2496, 0), finch_size(_D_frontier_2445, 0))
                        _D_frontier_2445 = glam_release!(_D_frontier_2445, glam_args)
                    end
                    __D_reached_2446_merged_2494 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2496, 0), ))
                    _remaining_2466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_2446, glam_args)
                    (__D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _D_reached_2446, _G_H_2454, _G_L_2451, _bucket_2465, _condition_2471, _delta_2443, _start_2444, D, ) = kernel_b4a8bc353b7c443880894c3c3cd89ec2(_active_result_2496, __D_reached_2446_new_2493, _D_reached_2446, D, _bucket_2465, _start_2444, _delta_2443, __D_frontier_2445_prev_2479, __G_H_2454_T_2542, __G_H_2454_degree_2546, __G_H_2454_nonfill_2495, __G_L_2451_T_2527, __G_L_2451_degree_2530, __G_L_2451_nonfill_2490, _G_H_2454, _G_L_2451, __D_reached_2446_merged_2494, _remaining_2466, _condition_2471, finch_size(_active_result_2496, 0), finch_size(D, 0), finch_size(__D_reached_2446_merged_2494, 0))
                    __D_reached_2446_new_2493 = glam_release!(__D_reached_2446_new_2493, glam_args)
                    _active_result_2496 = glam_release!(_active_result_2496, glam_args)
                    _remaining_2466 = glam_release!(_remaining_2466, glam_args)
                end
                _condition_2471 = glam_release!(_condition_2471, glam_args)
                break
            end
            _condition_2471 = glam_release!(_condition_2471, glam_args)
            _G_H_2454 = glam_release!(_G_H_2454, glam_args)
            _G_L_2451 = glam_release!(_G_L_2451, glam_args)
            _bucket_2465 = glam_release!(_bucket_2465, glam_args)
            _delta_2443 = glam_release!(_delta_2443, glam_args)
            _start_2444 = glam_release!(_start_2444, glam_args)
        end
    else
        _condition_2474 = glam_release!(_condition_2474, glam_args)
        _init_arg_2577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_2577, D, G, ) = kernel_00b5b4fcbfde4aa481939d91e615631b(D, G, _init_arg_2577)
        _init_arg_2577 = glam_release!(_init_arg_2577, glam_args)
        _changed_2575 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2575, D, G, ) = kernel_130c5930d579495ba902983df43491a4(D, G, _changed_2575)
        while _changed_2575[]
            _changed_2575 = glam_release!(_changed_2575, glam_args)
            _D_prev_2481 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            (_D_prev_2481, D, G, ) = kernel_d10e3bd9414f4127ae2cb5598e5d33af(D, G, _D_prev_2481, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            __G_T_2550_found_2569 = glam_has_transpose(G, (1, 0,))
            if __G_T_2550_found_2569[]
                __G_T_2550_found_2569 = glam_release!(__G_T_2550_found_2569, glam_args)
                _G_T_2550 = glam_transpose(G, (1, 0,))
            else
                __G_T_2550_found_2569 = glam_release!(__G_T_2550_found_2569, glam_args)
                _init_arg_2570 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _init_arg_2571 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_D_prev_2481, _init_arg_2570, _init_arg_2571, D, G, ) = kernel_f6a7194161364c78a3c1f8c30a93e86a(G, _D_prev_2481, D, _init_arg_2570, _init_arg_2571)
                _init_arg_2570 = glam_release!(_init_arg_2570, glam_args)
                _init_arg_2571 = glam_release!(_init_arg_2571, glam_args)
                _G_T_2550 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_2550_staged_5005 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_2481, _G_T_2550, D, G, ) = kernel_eb3b2e68a3c94f4fac8bf4b482832b6b(G, _D_prev_2481, D, _G_T_2550, __G_T_2550_staged_5005, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2550_staged_5005, 0), finch_size(__G_T_2550_staged_5005, 1))
                __G_T_2550_staged_5005 = glam_release!(__G_T_2550_staged_5005, glam_args)
            end
            _G_degree_2553 = glam_out_degree(G)
            _init_arg_2574 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_2481, _G_T_2550, _G_degree_2553, _init_arg_2574, D, G, ) = kernel_428ca7becd2f425996af0e51d193ed97(D, _D_prev_2481, _G_T_2550, _G_degree_2553, G, _init_arg_2574)
            _init_arg_2574 = glam_release!(_init_arg_2574, glam_args)
            _changed_2572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_2481, _G_T_2550, _G_degree_2553, _changed_2572, D, G, ) = kernel_5fe33e8350f14d0d9cf74524acbf3fbc(_D_prev_2481, _G_T_2550, _G_degree_2553, D, G, _changed_2572)
            while _changed_2572[]
                _changed_2572 = glam_release!(_changed_2572, glam_args)
                _D_prev_2573 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
                _active_2482 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                (_D_prev_2481, _D_prev_2573, _G_T_2550, _G_degree_2553, _active_2482, D, G, ) = kernel_c19227dd5e404b909746b52236a1774d(D, _D_prev_2481, _G_T_2550, _G_degree_2553, G, _D_prev_2573, _active_2482, finch_size(D, 0), finch_size(_D_prev_2481, 0), finch_size(_active_2482, 0))
                __active_2482_stored_2551 = glam_stored(_active_2482)
                _push_pull_degree_sum_2552 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_2554 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_2555 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2556 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_2481, _D_prev_2573, _G_T_2550, _G_degree_2553, _active_2482, _push_pull_condition_2556, D, G, ) = kernel_33afe83b4c1141188f68ffb41c877d2e(_active_2482, _G_degree_2553, _G_T_2550, __active_2482_stored_2551, G, _D_prev_2481, _D_prev_2573, D, _push_pull_degree_sum_2552, _push_pull_cost_2554, _push_pull_cost_2555, _push_pull_condition_2556, finch_size(_active_2482, 0))
                __active_2482_stored_2551 = glam_release!(__active_2482_stored_2551, glam_args)
                _push_pull_cost_2554 = glam_release!(_push_pull_cost_2554, glam_args)
                _push_pull_cost_2555 = glam_release!(_push_pull_cost_2555, glam_args)
                _push_pull_degree_sum_2552 = glam_release!(_push_pull_degree_sum_2552, glam_args)
                if _push_pull_condition_2556[]
                    _push_pull_condition_2556 = glam_release!(_push_pull_condition_2556, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(_G_T_2550, 0), ))
                    _short_circuit_5126 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_prev_2481, _D_prev_2573, _G_T_2550, _G_degree_2553, D, D_new, G, ) = kernel_c3b0249b5438417a8e4059f327cc0431(_active_2482, _G_T_2550, _D_prev_2481, _D_prev_2573, _G_degree_2553, D, G, D_new, _short_circuit_5126, finch_size(_active_2482, 0), finch_size(_G_T_2550, 0))
                    _active_2482 = glam_release!(_active_2482, glam_args)
                    _short_circuit_5126 = glam_release!(_short_circuit_5126, glam_args)
                else
                    _push_pull_condition_2556 = glam_release!(_push_pull_condition_2556, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(G, 1), ))
                    (_D_prev_2481, _D_prev_2573, _G_T_2550, _G_degree_2553, D, D_new, G, ) = kernel_d41cc785cd9b45efba3b2f37910323e6(_active_2482, G, _D_prev_2481, _D_prev_2573, _G_T_2550, _G_degree_2553, D, D_new, finch_size(_active_2482, 0), finch_size(G, 1))
                    _active_2482 = glam_release!(_active_2482, glam_args)
                end
                _changed_2572 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_2481, _G_T_2550, _G_degree_2553, _changed_2572, D, G, ) = kernel_e8c00d1e65b24907a297696099a63566(D, D_new, _D_prev_2573, _D_prev_2481, _G_T_2550, _G_degree_2553, G, _changed_2572, finch_size(D, 0), finch_size(D_new, 0))
                _D_prev_2573 = glam_release!(_D_prev_2573, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_2572 = glam_release!(_changed_2572, glam_args)
            break
        end
        _changed_2575 = glam_release!(_changed_2575, glam_args)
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
