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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22245 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#22245, D_new, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#22281 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22282 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22282, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_1ec157c6ccc34b8092017d2c45ab33f9(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= (0 <= v2[v11,v10])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v0,v3,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#22259 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22280 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22280, #delta#22247, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f5a5b511254243f5b1dc2ef07c750ad0(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v9 = 1:v6
            v3[] <<min>>= v0[v9]
        end
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= Finch.or(isequal(v1[v11,v10],Inf),!((v2[] <= v1[v11,v10])))
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22261 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22268 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#22260, #condition#22268, #delta#22247, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_31552d452f494c098f3ee819d28a7639(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22283_stored#22284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22283 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22262 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22267 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22283_stored#22284, #D_bucket#22249, #G_T#22283, #G_stored#22285, #bucket#22260, #condition#22267, #delta#22247, #hi#22264, #lo#22263, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_baf1bfecb05d4c66bab01b2cf1bceed0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v19 = 1:v13
            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v19] >= v8[]),(v3[v19] < v9[])),v3[v19],Inf)
        end
        v11 .= 0
        for v20 = 1:v18
            v11[] += !isequal(v10[v20],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v4,v10,v5,v6,v1,v12,v2,v9,v8,v0,v3,v7
    end
end)

# block kernel 5
# arguments: #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22283 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22283_stored#22284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22286 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22287 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22288 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22283_stored#22284, #D_bucket#22249, #D_bucket_prev#22250, #G_T#22283, #G_stored#22285, #bucket#22260, #delta#22247, #hi#22264, #lo#22263, #push_pull_condition#22288, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_b7a2414b475d4178a3b327d68ba95541(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v22 = 1:v15
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v0,v11,v1,v4,v5,v6,v7,v8,v14,v9,v10,v3
    end
end)

# block kernel 6
# arguments: #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22283 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22283_stored#22284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22265 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#22493 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#22283_stored#22284, #D_bucket_prev#22250, #D_reached#22265, #G_T#22283, #G_stored#22285, #bucket#22260, #delta#22247, #hi#22264, #lo#22263, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
    Finch.@finch_kernel function kernel_c794e860a950457a8fdff88bd4e8a1b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        for v22 = 1:v15
            v13 .= Inf
            for v23 = 1:v14
                v13[] <<min>>= (v0[v23] + v1[v23,v22])
            end
            if !isequal(v13[],Inf)
                v12[v22] <<min>>= v13[]
            end
        end
        return v2,v3,v12,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22283_stored#22284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22283 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22265 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22283_stored#22284, #D_bucket_prev#22250, #D_reached#22265, #G_T#22283, #G_stored#22285, #bucket#22260, #delta#22247, #hi#22264, #lo#22263, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_6644f9af76e74791b07945c274deab96(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= Inf
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                for v22 = 1:v15
                    if !isequal((v0[v21] + v1[v22,v21]),Inf)
                        v12[v22] <<min>>= (v0[v21] + v1[v22,v21])
                    end
                end
            end
        end
        return v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22265 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22283_stored#22284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22283 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22262 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22267 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22283_stored#22284, #D_bucket#22249, #G_T#22283, #G_stored#22285, #bucket#22260, #condition#22267, #delta#22247, #hi#22264, #lo#22263, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
    Finch.@finch_kernel function kernel_b1e92f5ec51a411db5a01e83e8098bb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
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
        return v5,v12,v6,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 9
# arguments: #bucket#22260 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22283_stored#22284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22283 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#22261 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22268 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22283_stored#22284, #G_T#22283, #G_stored#22285, #bucket#22260, #condition#22268, #delta#22247, #start#22248, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
    Finch.@finch_kernel function kernel_4a0a766ad18043c2ba523613cced05e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v0[] += 1
        v8 .= 0
        for v15 = 1:v10
            v8[] += Finch.and((v1[v15] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15],Inf))
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 10
# arguments: #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22253 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#22256 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22269 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22270 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22279 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#22256, #G_L#22253, #bucket#22269, #condition#22279, #delta#22247, #start#22248, D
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
    Finch.@finch_kernel function kernel_c337b6927e4a48899774764b70f21030(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 11
# arguments: #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22269 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22256 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22253 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22272 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22271 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22278 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22249, #G_H#22256, #G_L#22253, #bucket#22269, #condition#22278, #delta#22247, #hi#22273, #lo#22272, #start#22248, D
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
    Finch.@finch_kernel function kernel_ab1f18b2bd1b4398a012c0a7c0922313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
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

# block kernel 12
# arguments: #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22253 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22272 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#22256 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22269 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22274 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22271 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22278 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22249, #G_H#22256, #G_L#22253, #bucket#22269, #condition#22278, #delta#22247, #hi#22273, #lo#22272, #start#22248, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v16 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_303b81083d9d4ceaaffc8470bd9664f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v19,v20)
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
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v16
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v13
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v0,v5,v1,v6,v12,v7,v4,v3,v8,v2
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22272 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#22256 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22269 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22248 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#22253 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22249 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#22276 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#22270 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22279 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#22256, #G_L#22253, #bucket#22269, #condition#22279, #delta#22247, #start#22248, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_54e69ae9c8804d9e97a4779091d28144(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v12
            v8[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf)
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
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 14
# arguments: ##G_T#22289_stored#22290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#22295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22289_stored#22290, #G_T#22289, #G_stored#22291, #changed#22295, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_29a994011dba4a2f9df61d1554651836(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22289_stored#22290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#22296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#22299 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22289_stored#22290, #D_new_prev#22299, #D_prev#22296, #G_T#22289, #G_stored#22291, #push_pull_condition#22294, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_aaeb6cd1251a4060b493b77c58f5b423(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v6 .= Inf
        for v19 = 1:v11
            v6[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        v7 .= Inf
        for v20 = 1:v12
            v7[v20] <<Finch.initwrite(Inf)>>= v1[v20]
        end
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (max(finch_size(v2,0),1) * max(min(finch_size(v0,0),v3[]),1))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v4,0)),1) * max(v5[],1))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v8[] <= v9[])
        return v3,v7,v6,v2,v5,v10,v0,v4
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22289_stored#22290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#22299 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#22766 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#22289_stored#22290, #D_new_prev#22299, #D_prev#22296, #G_T#22289, #G_stored#22291, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.ShortCircuitScalar{Inf, Float64}()
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_cc2ec55195244e0db08226f72a6b697b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= Inf
        for v17 = 1:v10
            v8 .= Inf
            for v18 = 1:v9
                v8[] <<min>>= (v0[v18] + v1[v18,v17])
            end
            v7[v17] <<min>>= v8[]
        end
        return v2,v3,v4,v1,v5,v0,v7,v6
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22289_stored#22290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#22299 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22289_stored#22290, #D_new_prev#22299, #D_prev#22296, #G_T#22289, #G_stored#22291, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_9a7e0e30109e4389a96111d499cdf994(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v7 .= Inf
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                for v17 = 1:v10
                    v7[v17] <<min>>= (v0[v16] + v1[v17,v16])
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22296 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#22299 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22289_stored#22290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_changed#22298 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#22301 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#22295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22289_stored#22290, #G_T#22289, #G_stored#22291, #changed#22295, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_9457708c0bd344dcb99d384df782136b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v19 = 1:v12
            v0[v19] <<min>>= v1[v19]
        end
        v8 .= false
        for v20 = 1:v11
            v8[] |= !isequal(v0[v20],v2[v20])
        end
        v9 .= false
        for v21 = 1:v12
            v9[] |= !isequal(v1[v21],v3[v21])
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v6,v10,v0,v1,v7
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
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_22245, D_new, D, _ok_22281, _condition_22282, _delta_22247, _start_22248, _ok_22259, _condition_22280, _bucket_22260, _remaining_22261, _condition_22268, _G_T_22283, _G_stored_22285, __G_T_22283_stored_22284, _lo_22263, _hi_22264, _D_bucket_22249, _count_22262, _condition_22267, _D_bucket_prev_22250, _push_pull_cost_22286, _push_pull_cost_22287, _push_pull_condition_22288, _D_reached_22265, _short_circuit_22493, _G_L_22253, _G_H_22256, _bucket_22269, _remaining_22270, _condition_22279, _lo_22272, _hi_22273, _count_22271, _condition_22278, _D_reached_22274, _D_reached_heavy_22276, _G_T_22289, _G_stored_22291, __G_T_22289_stored_22290, _changed_22295, _D_prev_22296, _D_new_prev_22299, _push_pull_cost_22292, _push_pull_cost_22293, _push_pull_condition_22294, _short_circuit_22766, _D_changed_22298, _D_new_changed_22301
    glam_args = (G, source, )
    _init_arg_22245 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_22245, D_new, G, source, ) = kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(G, D_new, source, _init_arg_22245)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22245[]))), Int(_init_arg_22245[])))
    _init_arg_22245 = glam_release!(_init_arg_22245, glam_args)
    _ok_22281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_22282 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_22282, D, D_new, G, ) = kernel_1ec157c6ccc34b8092017d2c45ab33f9(D, source, G, D_new, _ok_22281, _condition_22282, finch_size(G, 0), finch_size(G, 1))
    _ok_22281 = glam_release!(_ok_22281, glam_args)
    if _condition_22282[]
        _condition_22282 = glam_release!(_condition_22282, glam_args)
        _delta_22247 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_22248 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_22259 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_22280 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_22280, _delta_22247, _start_22248, D, G, ) = kernel_f5a5b511254243f5b1dc2ef07c750ad0(D, G, _delta_22247, _start_22248, _ok_22259, _condition_22280, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_22259 = glam_release!(_ok_22259, glam_args)
        if _condition_22280[]
            _condition_22280 = glam_release!(_condition_22280, glam_args)
            _bucket_22260 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_22261 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_22268 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_22260, _condition_22268, _delta_22247, _start_22248, D, G, ) = kernel_31552d452f494c098f3ee819d28a7639(_delta_22247, _start_22248, D, G, _bucket_22260, _remaining_22261, _condition_22268)
            _remaining_22261 = glam_release!(_remaining_22261, glam_args)
            _G_T_22283 = glam_transpose(G, (1, 0,))
            _G_stored_22285 = glam_dimension_size(G, 1)
            __G_T_22283_stored_22284 = glam_dimension_size(_G_T_22283, 1)
            while _condition_22268[]
                _condition_22268 = glam_release!(_condition_22268, glam_args)
                _lo_22263 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22264 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_22249 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_22262 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22267 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_22283_stored_22284, _D_bucket_22249, _G_T_22283, _G_stored_22285, _bucket_22260, _condition_22267, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, G, ) = kernel_baf1bfecb05d4c66bab01b2cf1bceed0(_start_22248, _bucket_22260, _delta_22247, D, __G_T_22283_stored_22284, _G_T_22283, _G_stored_22285, G, _lo_22263, _hi_22264, _D_bucket_22249, _count_22262, _condition_22267, finch_size(D, 0), finch_size(_D_bucket_22249, 0))
                _count_22262 = glam_release!(_count_22262, glam_args)
                while _condition_22267[]
                    _condition_22267 = glam_release!(_condition_22267, glam_args)
                    _D_bucket_prev_22250 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_22249, 0), ))
                    _push_pull_cost_22286 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_22287 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_22288 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_22283_stored_22284, _D_bucket_22249, _D_bucket_prev_22250, _G_T_22283, _G_stored_22285, _bucket_22260, _delta_22247, _hi_22264, _lo_22263, _push_pull_condition_22288, _start_22248, D, G, ) = kernel_b7a2414b475d4178a3b327d68ba95541(_D_bucket_22249, _G_T_22283, __G_T_22283_stored_22284, G, _G_stored_22285, _bucket_22260, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, _D_bucket_prev_22250, _push_pull_cost_22286, _push_pull_cost_22287, _push_pull_condition_22288, finch_size(_D_bucket_22249, 0))
                    _push_pull_cost_22286 = glam_release!(_push_pull_cost_22286, glam_args)
                    _push_pull_cost_22287 = glam_release!(_push_pull_cost_22287, glam_args)
                    if _push_pull_condition_22288[]
                        _push_pull_condition_22288 = glam_release!(_push_pull_condition_22288, glam_args)
                        _D_reached_22265 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_22283, 0), ))
                        _short_circuit_22493 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_22283_stored_22284, _D_bucket_prev_22250, _D_reached_22265, _G_T_22283, _G_stored_22285, _bucket_22260, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, G, ) = kernel_c794e860a950457a8fdff88bd4e8a1b7(_D_bucket_22249, _G_T_22283, __G_T_22283_stored_22284, _D_bucket_prev_22250, _G_stored_22285, _bucket_22260, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, G, _D_reached_22265, _short_circuit_22493, finch_size(_D_bucket_22249, 0), finch_size(_G_T_22283, 0))
                        _D_bucket_22249 = glam_release!(_D_bucket_22249, glam_args)
                        _short_circuit_22493 = glam_release!(_short_circuit_22493, glam_args)
                    else
                        _push_pull_condition_22288 = glam_release!(_push_pull_condition_22288, glam_args)
                        _D_reached_22265 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_22283_stored_22284, _D_bucket_prev_22250, _D_reached_22265, _G_T_22283, _G_stored_22285, _bucket_22260, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, G, ) = kernel_6644f9af76e74791b07945c274deab96(_D_bucket_22249, G, __G_T_22283_stored_22284, _D_bucket_prev_22250, _G_T_22283, _G_stored_22285, _bucket_22260, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, _D_reached_22265, finch_size(_D_bucket_22249, 0), finch_size(G, 1))
                        _D_bucket_22249 = glam_release!(_D_bucket_22249, glam_args)
                    end
                    _D_bucket_22249 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_22262 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22267 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_22283_stored_22284, _D_bucket_22249, _G_T_22283, _G_stored_22285, _bucket_22260, _condition_22267, _delta_22247, _hi_22264, _lo_22263, _start_22248, D, G, ) = kernel_b1e92f5ec51a411db5a01e83e8098bb1(D, _D_reached_22265, _lo_22263, _hi_22264, _D_bucket_prev_22250, __G_T_22283_stored_22284, _G_T_22283, _G_stored_22285, _bucket_22260, _delta_22247, _start_22248, G, _D_bucket_22249, _count_22262, _condition_22267, finch_size(D, 0), finch_size(_D_reached_22265, 0), finch_size(_D_bucket_22249, 0))
                    _D_bucket_prev_22250 = glam_release!(_D_bucket_prev_22250, glam_args)
                    _D_reached_22265 = glam_release!(_D_reached_22265, glam_args)
                    _count_22262 = glam_release!(_count_22262, glam_args)
                end
                _condition_22267 = glam_release!(_condition_22267, glam_args)
                _remaining_22261 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22268 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_22283_stored_22284, _G_T_22283, _G_stored_22285, _bucket_22260, _condition_22268, _delta_22247, _start_22248, D, G, ) = kernel_4a0a766ad18043c2ba523613cced05e1(_bucket_22260, D, _start_22248, _delta_22247, __G_T_22283_stored_22284, _G_T_22283, _G_stored_22285, G, _remaining_22261, _condition_22268, finch_size(D, 0))
                _D_bucket_22249 = glam_release!(_D_bucket_22249, glam_args)
                _hi_22264 = glam_release!(_hi_22264, glam_args)
                _lo_22263 = glam_release!(_lo_22263, glam_args)
                _remaining_22261 = glam_release!(_remaining_22261, glam_args)
            end
            _condition_22268 = glam_release!(_condition_22268, glam_args)
            __G_T_22283_stored_22284 = glam_release!(__G_T_22283_stored_22284, glam_args)
            _G_T_22283 = glam_release!(_G_T_22283, glam_args)
            _G_stored_22285 = glam_release!(_G_stored_22285, glam_args)
            _bucket_22260 = glam_release!(_bucket_22260, glam_args)
            _delta_22247 = glam_release!(_delta_22247, glam_args)
            _start_22248 = glam_release!(_start_22248, glam_args)
        else
            _condition_22280 = glam_release!(_condition_22280, glam_args)
            _G_L_22253 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_22256 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_22269 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_22270 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_22279 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_22256, _G_L_22253, _bucket_22269, _condition_22279, _delta_22247, _start_22248, D, ) = kernel_c337b6927e4a48899774764b70f21030(_delta_22247, G, _start_22248, D, _G_L_22253, _G_H_22256, _bucket_22269, _remaining_22270, _condition_22279, finch_size(G, 0), finch_size(G, 1))
            _remaining_22270 = glam_release!(_remaining_22270, glam_args)
            while _condition_22279[]
                _condition_22279 = glam_release!(_condition_22279, glam_args)
                _lo_22272 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22273 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_22249 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_22271 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22278 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_22249, _G_H_22256, _G_L_22253, _bucket_22269, _condition_22278, _delta_22247, _hi_22273, _lo_22272, _start_22248, D, ) = kernel_ab1f18b2bd1b4398a012c0a7c0922313(_start_22248, _bucket_22269, _delta_22247, D, _G_H_22256, _G_L_22253, _lo_22272, _hi_22273, _D_bucket_22249, _count_22271, _condition_22278, finch_size(D, 0), finch_size(_D_bucket_22249, 0))
                _count_22271 = glam_release!(_count_22271, glam_args)
                while _condition_22278[]
                    _condition_22278 = glam_release!(_condition_22278, glam_args)
                    _D_bucket_prev_22250 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_22249, 0), ))
                    _D_reached_22274 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22249, 0), ))
                    _count_22271 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22278 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_22250, _D_bucket_22249 = _D_bucket_22249, _D_bucket_prev_22250
                    (_D_bucket_22249, _G_H_22256, _G_L_22253, _bucket_22269, _condition_22278, _delta_22247, _hi_22273, _lo_22272, _start_22248, D, ) = kernel_303b81083d9d4ceaaffc8470bd9664f1(_D_bucket_22249, _G_L_22253, D, _lo_22272, _hi_22273, _G_H_22256, _bucket_22269, _delta_22247, _start_22248, _D_bucket_prev_22250, _D_reached_22274, _count_22271, _condition_22278, finch_size(_D_bucket_22249, 0), finch_size(_G_L_22253, 1), finch_size(D, 0), finch_size(_D_bucket_prev_22250, 0), finch_size(_D_reached_22274, 0))
                    _D_bucket_prev_22250 = glam_release!(_D_bucket_prev_22250, glam_args)
                    _D_reached_22274 = glam_release!(_D_reached_22274, glam_args)
                    _count_22271 = glam_release!(_count_22271, glam_args)
                end
                _condition_22278 = glam_release!(_condition_22278, glam_args)
                _D_bucket_22249 = glam_release!(_D_bucket_22249, glam_args)
                _D_bucket_22249 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_22276 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_22270 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22279 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_22256, _G_L_22253, _bucket_22269, _condition_22279, _delta_22247, _start_22248, D, ) = kernel_54e69ae9c8804d9e97a4779091d28144(D, _lo_22272, _hi_22273, _G_H_22256, _bucket_22269, _start_22248, _delta_22247, _G_L_22253, _D_bucket_22249, _D_reached_heavy_22276, _remaining_22270, _condition_22279, finch_size(D, 0), finch_size(_G_H_22256, 1), finch_size(_D_bucket_22249, 0), finch_size(_D_reached_heavy_22276, 0))
                _D_bucket_22249 = glam_release!(_D_bucket_22249, glam_args)
                _D_reached_heavy_22276 = glam_release!(_D_reached_heavy_22276, glam_args)
                _hi_22273 = glam_release!(_hi_22273, glam_args)
                _lo_22272 = glam_release!(_lo_22272, glam_args)
                _remaining_22270 = glam_release!(_remaining_22270, glam_args)
            end
            _condition_22279 = glam_release!(_condition_22279, glam_args)
            _G_H_22256 = glam_release!(_G_H_22256, glam_args)
            _G_L_22253 = glam_release!(_G_L_22253, glam_args)
            _bucket_22269 = glam_release!(_bucket_22269, glam_args)
            _delta_22247 = glam_release!(_delta_22247, glam_args)
            _start_22248 = glam_release!(_start_22248, glam_args)
        end
    else
        _condition_22282 = glam_release!(_condition_22282, glam_args)
        _G_T_22289 = glam_transpose(G, (1, 0,))
        _G_stored_22291 = glam_dimension_size(G, 1)
        __G_T_22289_stored_22290 = glam_dimension_size(_G_T_22289, 1)
        _changed_22295 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_22289_stored_22290, _G_T_22289, _G_stored_22291, _changed_22295, D, D_new, G, ) = kernel_29a994011dba4a2f9df61d1554651836(__G_T_22289_stored_22290, _G_T_22289, _G_stored_22291, D, D_new, G, _changed_22295)
        while _changed_22295[]
            _changed_22295 = glam_release!(_changed_22295, glam_args)
            _D_prev_22296 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _D_new_prev_22299 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), ))
            _push_pull_cost_22292 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_22293 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_22294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_22289_stored_22290, _D_new_prev_22299, _D_prev_22296, _G_T_22289, _G_stored_22291, _push_pull_condition_22294, D, G, ) = kernel_aaeb6cd1251a4060b493b77c58f5b423(D, D_new, _G_T_22289, __G_T_22289_stored_22290, G, _G_stored_22291, _D_prev_22296, _D_new_prev_22299, _push_pull_cost_22292, _push_pull_cost_22293, _push_pull_condition_22294, finch_size(D, 0), finch_size(D_new, 0))
            _push_pull_cost_22292 = glam_release!(_push_pull_cost_22292, glam_args)
            _push_pull_cost_22293 = glam_release!(_push_pull_cost_22293, glam_args)
            if _push_pull_condition_22294[]
                _push_pull_condition_22294 = glam_release!(_push_pull_condition_22294, glam_args)
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_22289, 0), ))
                _short_circuit_22766 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_22289_stored_22290, _D_new_prev_22299, _D_prev_22296, _G_T_22289, _G_stored_22291, D, D_new, G, ) = kernel_cc2ec55195244e0db08226f72a6b697b(D, _G_T_22289, __G_T_22289_stored_22290, _D_new_prev_22299, _D_prev_22296, _G_stored_22291, G, D_new, _short_circuit_22766, finch_size(D, 0), finch_size(_G_T_22289, 0))
                _short_circuit_22766 = glam_release!(_short_circuit_22766, glam_args)
            else
                _push_pull_condition_22294 = glam_release!(_push_pull_condition_22294, glam_args)
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                (__G_T_22289_stored_22290, _D_new_prev_22299, _D_prev_22296, _G_T_22289, _G_stored_22291, D, D_new, G, ) = kernel_9a7e0e30109e4389a96111d499cdf994(D, G, __G_T_22289_stored_22290, _D_new_prev_22299, _D_prev_22296, _G_T_22289, _G_stored_22291, D_new, finch_size(D, 0), finch_size(G, 1))
            end
            _D_changed_22298 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _D_new_changed_22301 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_22295 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_22289_stored_22290, _G_T_22289, _G_stored_22291, _changed_22295, D, D_new, G, ) = kernel_9457708c0bd344dcb99d384df782136b(D, D_new, _D_prev_22296, _D_new_prev_22299, __G_T_22289_stored_22290, _G_T_22289, _G_stored_22291, G, _D_changed_22298, _D_new_changed_22301, _changed_22295, finch_size(D, 0), finch_size(D_new, 0))
            _D_changed_22298 = glam_release!(_D_changed_22298, glam_args)
            _D_new_changed_22301 = glam_release!(_D_new_changed_22301, glam_args)
            _D_new_prev_22299 = glam_release!(_D_new_prev_22299, glam_args)
            _D_prev_22296 = glam_release!(_D_prev_22296, glam_args)
        end
        _changed_22295 = glam_release!(_changed_22295, glam_args)
        __G_T_22289_stored_22290 = glam_release!(__G_T_22289_stored_22290, glam_args)
        _G_T_22289 = glam_release!(_G_T_22289, glam_args)
        _G_stored_22291 = glam_release!(_G_stored_22291, glam_args)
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
