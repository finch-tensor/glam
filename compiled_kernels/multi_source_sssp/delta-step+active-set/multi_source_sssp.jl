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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#30122 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#30123 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #condition#30123, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_983b6d2ed6fc414885eba89c4576f60d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v6 .= Inf
        for v15 = 1:v9
            for v16 = 1:v10
                v6[v16,v15] <<Finch.initwrite(Inf)>>= ifelse(v0[v16,v15],0.0,Inf)
            end
        end
        v7 .= true
        for v17 = 1:v11
            for v18 = 1:v12
                v7[] &= (0 <= v1[v18,v17])
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v7[]
        return v2,v3,v4,v5,v8,v6,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#30087 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30088 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#30083, #init_arg#30087, #init_arg#30088, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_bd050576b6ee4bc49330376f95ec8dc9(v0,v1,v2,v3,v4,v5,v6,v7)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#30097 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#30121 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#30085, #condition#30121, #delta#30083, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_c9a80110572c48b8a996b2d6ac9a8f0b(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v5[] &= Finch.or(isequal(v0[v14,v13],Inf),!((v1[] <= v0[v14,v13])))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#30099 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30107 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30130 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30131 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#30098, #condition#30107, #delta#30083, #init_arg#30130, #init_arg#30131, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e0fd646ef84a4231b859812c6d2472c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v5,v7,v1,v8,v9,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30100 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#30085, #active#30124, #bucket#30098, #condition#30106, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_bf1c9c2aa50949cc87f552f7273a1435(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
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

# block kernel 5
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30103 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30100 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30106 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30141 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30142 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #condition#30106, #delta#30083, #hi#30102, #init_arg#30141, #init_arg#30142, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_5b5799b1af714fb1af262bfb93197a65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v20,v23,v24,v25,v26)
        v10 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v9[v28,v27],Inf)
                    for v29 = 1:v18
                        if !isequal((v9[v28,v27] + v1[v29,v28]),Inf)
                            v10[v29,v27] <<min>>= (v9[v28,v27] + v1[v29,v28])
                        end
                    end
                end
            end
        end
        for v30 = 1:v25
            for v31 = 1:v26
                v2[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v0 .= Inf
        for v32 = 1:v19
            for v33 = 1:v20
                v0[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v33,v32] >= v3[]),(v2[v33,v32] < v4[])),v2[v33,v32],Inf)
            end
        end
        v11 .= 0
        for v34 = 1:v15
            for v35 = 1:v16
                v11[] += !isequal(v0[v35,v34],v9[v35,v34])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v0,v9,v5,v6,v12,v7,v4,v13,v14,v3,v8,v2,v1
    end
end)

# block kernel 6
# arguments: ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30106 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_in_dense#30143, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #condition#30106, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf3beb84dc244ab38557f3506c26aa91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30103 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30100 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_in_dense#30143, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #condition#30106, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_3ec275c977e34a48a0e65fc67edd9525(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v22,v25,v26,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        for v31 = 1:v25
            for v32 = 1:v26
                if !isequal(v11[v32,v31],Inf)
                    v0[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v25
            for v34 = 1:v26
                if !isequal(v11[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v11[v34,v33] + v2[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v11[v34,v33] + v2[v35,v34])
                        end
                    end
                end
            end
        end
        for v36 = 1:v27
            for v37 = 1:v28
                v3[v37,v36] <<min>>= v12[v37,v36]
            end
        end
        v1 .= Inf
        for v38 = 1:v21
            for v39 = 1:v22
                v1[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v39,v38] >= v4[]),(v3[v39,v38] < v5[])),v3[v39,v38],Inf)
            end
        end
        v13 .= 0
        for v40 = 1:v17
            for v41 = 1:v18
                v13[] += !isequal(v1[v41,v40],v0[v41,v40])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_nnz#30146 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30124_use_dense#30144 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30124_to_sparse#30145 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_to_sparse#30145, ##active#30124_use_dense#30144, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_9845a2bebf0e405689ea489b50ab16c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v10 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                v10[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
            end
        end
        v11 .= 0
        for v28 = 1:v24
            for v29 = 1:v25
                v11[] += !isequal(v10[v29,v28],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_use_dense#30144 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30124_alt#30140, ##active#30124_use_dense#30144, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_47b79bec5d5c47199ee8d874cf0d00e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                if !isequal(v0[v25,v24],Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
                end
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30124_alt#30140, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_fde2923ad4854c94aad5b424e9b6a8f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                if !isequal(ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf),Inf)
                    v10[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf)
                end
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: ##active#30124_stored#30147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_use_dense#30144 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_use_dense#30144, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0d0b28e597d1468db4b9827d9dda7dae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_use_dense#30144 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30124_alt#30140, ##active#30124_use_dense#30144, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_beef29ba31704e6eafb078ea9d7d0812(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
            end
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: ##active#30124_use_dense#30144 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_in_dense#30143, ##active#30124_use_dense#30144, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_97aa65fa046544fb848023932b0492ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30103 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30124_alt#30140, ##active#30124_in_dense#30143, #D_bucket_prev#30086, #D_reached#30103, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0f498c725420498998dc480be2d0c7cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 15
# arguments: ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30103 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30124_alt#30140, ##active#30124_in_dense#30143, #D_bucket_prev#30086, #D_reached#30103, #active#30124, #bucket#30098, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_25f02a3bf6c148178e5e551e82ca01ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30103 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#30101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30100 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_in_dense#30143, #D_bucket#30085, #D_bucket_prev#30086, #active#30124, #bucket#30098, #condition#30106, #delta#30083, #hi#30102, #lo#30101, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_1abd3872a4cd48cc903b38be93440996(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27,v28)
        for v29 = 1:v17
            for v30 = 1:v18
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32,v31] >= v2[]),(v0[v32,v31] < v3[])),v0[v32,v31],Inf)
            end
        end
        v13 .= 0
        for v33 = 1:v27
            for v34 = 1:v28
                v13[] += !isequal(v12[v34,v33],v4[v34,v33])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 17
# arguments: ##active#30124_in_dense#30143 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30124_in_alt#30148 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30124_alt#30140, ##active#30124_in_alt#30148, #active#30124, #bucket#30098, #delta#30083, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1f70d94c81ad4feda19f2df9344338f3(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 18
# arguments: ##active#30124_alt#30140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #active#30124, #bucket#30098, #delta#30083, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_07b5b9a8843d4807822c28bcc985b7e9(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 19
# arguments: #bucket#30098 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#30099 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30107 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#30124, #bucket#30098, #condition#30107, #delta#30083, #start#30084, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_62e68f3576d74364b5ae3f203c536563(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

# block kernel 20
# arguments: #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#30109 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30120 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#30094, #G_L#30091, #bucket#30108, #condition#30120, #delta#30083, #start#30084, D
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
    Finch.@finch_kernel function kernel_69fc80b6c93d47639f528a5585dd0ca1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 21
# arguments: #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#30085, #G_H#30094, #G_L#30091, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1a8a6c3c084e4bd4a88e2e6e51ec1ece(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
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

# block kernel 22
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30134 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30135 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #bucket#30108, #delta#30083, #hi#30112, #init_arg#30134, #init_arg#30135, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8e3d1521048f432fa2446640249c1df7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v9[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v0,v9,v1,v2,v3,v4,v5,v10,v11,v6,v7,v8
    end
end)

# block kernel 23
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30150 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30151 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #init_arg#30150, #init_arg#30151, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_3ac61056bc134ef7a6c3f6bb4a95342f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
        v11 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                if !isequal(v0[v31,v30],Inf)
                    for v32 = 1:v19
                        if !isequal((v0[v31,v30] + v1[v32,v31]),Inf)
                            v11[v32,v30] <<min>>= (v0[v31,v30] + v1[v32,v31])
                        end
                    end
                end
            end
        end
        for v33 = 1:v28
            for v34 = 1:v29
                v2[v34,v33] <<min>>= v11[v34,v33]
            end
        end
        v0 .= Inf
        for v35 = 1:v20
            for v36 = 1:v21
                v0[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v36,v35] >= v3[]),(v2[v36,v35] < v4[])),v2[v36,v35],Inf)
            end
        end
        v12 .= 0
        for v37 = 1:v16
            for v38 = 1:v17
                v12[] += !isequal(v0[v38,v37],v5[v38,v37])
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v6,1)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v15,v3,v10,v2
    end
end)

# block kernel 24
# arguments: ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_alt#30149, ##active#30125_in_dense#30152, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0310235b311f418d8ae7fc6c5180818f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_alt#30149, ##active#30125_in_dense#30152, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v28 = 1
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_0bc1f76d67404c69bfd08581d698f4fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
        v12 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                v12[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33,v32],v1[v33,v32]),v1[v33,v32],Inf)
            end
        end
        for v34 = 1:v28
            for v35 = 1:v29
                if !isequal(v12[v35,v34],Inf)
                    v0[v35,v34] := v1[v35,v34]
                end
            end
        end
        v13 .= Inf
        for v36 = 1:v28
            for v37 = 1:v29
                if !isequal(v12[v37,v36],Inf)
                    for v38 = 1:v21
                        if !isequal((v12[v37,v36] + v2[v38,v37]),Inf)
                            v13[v38,v36] <<min>>= (v12[v37,v36] + v2[v38,v37])
                        end
                    end
                end
            end
        end
        for v39 = 1:v30
            for v40 = 1:v31
                v3[v40,v39] <<min>>= v13[v40,v39]
            end
        end
        v1 .= Inf
        for v41 = 1:v22
            for v42 = 1:v23
                v1[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v42,v41] >= v4[]),(v3[v42,v41] < v5[])),v3[v42,v41],Inf)
            end
        end
        v14 .= 0
        for v43 = 1:v18
            for v44 = 1:v19
                v14[] += !isequal(v1[v44,v43],v0[v44,v43])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v6,v7,v1,v0,v8,v2,v12,v9,v15,v10,v5,v4,v11,v3
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_nnz#30155 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30125_use_dense#30153 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30125_to_sparse#30154 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_alt#30149, ##active#30125_to_sparse#30154, ##active#30125_use_dense#30153, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_e0b22e53d19d4581bea0f79e6210648d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        v12 .= 0
        for v31 = 1:v27
            for v32 = 1:v28
                v12[] += !isequal(v11[v32,v31],Inf)
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * (finch_size(v11,0) * finch_size(v11,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30153 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30125_alt#30149, ##active#30125_use_dense#30153, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_95f2dc932ae548c9bff5e535685dcb88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
                end
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 28
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30125_alt#30149, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_59676d0703ce4eb9b7c4ba396b7243e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v26 = 1:v12
            for v27 = 1:v13
                if !isequal(ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf),Inf)
                    v11[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
                end
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 29
# arguments: ##active#30125_stored#30156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_alt#30149, ##active#30125_use_dense#30153, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fc7e768f22a746508acd8d54c6933635(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30153 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30125_alt#30149, ##active#30125_use_dense#30153, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_35b1be2db557483ea58813e375c7879b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: ##active#30125_use_dense#30153 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_alt#30149, ##active#30125_in_dense#30152, ##active#30125_use_dense#30153, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5b74c2b41d6646fbbb38c95746bf231e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30125_alt#30149, ##active#30125_in_dense#30152, #D_bucket_prev#30086, #D_reached#30113, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7df5d134cb1d45d1a981e8fc0c523882(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    v2[v31,v30] := v1[v31,v30]
                end
            end
        end
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v3[v34,v33]),Inf)
                            v13[v34,v32] <<min>>= (v0[v33,v32] + v3[v34,v33])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v13,v6,v3,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 33
# arguments: ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30125_alt#30149, ##active#30125_in_dense#30152, #D_bucket_prev#30086, #D_reached#30113, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a52b386a12ac45deb4b2423c2588e87a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    v2[v31,v30] := v1[v31,v30]
                end
            end
        end
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v3[v34,v33]),Inf)
                            v13[v34,v32] <<min>>= (v0[v33,v32] + v3[v34,v33])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v13,v5,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30149 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_alt#30149, ##active#30125_in_dense#30152, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_0da656666b594b3bafa550dead3a8e15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
        for v32 = 1:v18
            for v33 = 1:v19
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        v13 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v13[v35,v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v35,v34] >= v2[]),(v0[v35,v34] < v3[])),v0[v35,v34],Inf)
            end
        end
        v14 .= 0
        for v36 = 1:v30
            for v37 = 1:v31
                v14[] += !isequal(v13[v37,v36],v4[v37,v36])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v5,v6,v13,v4,v7,v8,v9,v10,v15,v11,v3,v2,v12,v0
    end
end)

# block kernel 35
# arguments: ##active#30125_in_dense#30152 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_alt#30157 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30125_in_alt#30157, #G_H#30094, #G_L#30091, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_143c948a9fe44a929de294146bfa42d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30136 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30137 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#30085_prev#30126, #D_bucket#30085, #G_H#30094, #G_L#30091, #bucket#30108, #delta#30083, #init_arg#30136, #init_arg#30137, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f22653d6b6b44629911a51723e5c5f0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                v9[v25,v24] <<Finch.initwrite(Inf)>>= v8[v25,v24]
            end
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v8,1)
        return v9,v8,v3,v4,v5,v6,v10,v11,v7,v0
    end
end)

# block kernel 37
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#30116 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#30109 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30120 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30132 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30133 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#30085_prev#30126, #G_H#30094, #G_L#30091, #active#30127, #bucket#30108, #condition#30120, #delta#30083, #init_arg#30132, #init_arg#30133, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_8210ad17ed5c4da9824f0652f7011736(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
        v9 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v0[v29,v28] + v1[v30,v29]),Inf)
                            v9[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        for v31 = 1:v26
            for v32 = 1:v27
                v2[v32,v31] <<min>>= v9[v32,v31]
            end
        end
        v3[] += 1
        v10 .= 0
        for v33 = 1:v18
            for v34 = 1:v19
                v10[] += Finch.and((v2[v34,v33] >= (v4[] + (v3[] * v5[]))),!isequal(v2[v34,v33],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v6,v1,v7,v8,v3,v11,v5,v12,v13,v4,v2
    end
end)

# block kernel 38
# arguments: #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30120 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30168 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30169 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#30085_prev#30126, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30120, #delta#30083, #init_arg#30168, #init_arg#30169, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_00b81f57a7fa4deba210097a1941e3c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 39
# arguments: ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30120 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30120, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c36dc4c3dd784ed98d1605d1b7a0fb4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 40
# arguments: #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_8015029175b14e93ac0f93140237c665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v12[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v30,v29] >= v10[]),(v3[v30,v29] < v11[])),v3[v30,v29],Inf)
            end
        end
        v13 .= 0
        for v31 = 1:v27
            for v32 = 1:v28
                v13[] += !isequal(v12[v32,v31],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 41
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30159 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30160 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #init_arg#30159, #init_arg#30160, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_fc695f2085134852923207e6da7f4515(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
        v14 .= Inf
        for v37 = 1:v33
            for v38 = 1:v34
                if !isequal(v13[v38,v37],Inf)
                    for v39 = 1:v22
                        if !isequal((v13[v38,v37] + v1[v39,v38]),Inf)
                            v14[v39,v37] <<min>>= (v13[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        for v40 = 1:v35
            for v41 = 1:v36
                v2[v41,v40] <<min>>= v14[v41,v40]
            end
        end
        v0 .= Inf
        for v42 = 1:v23
            for v43 = 1:v24
                v0[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v43,v42] >= v3[]),(v2[v43,v42] < v4[])),v2[v43,v42],Inf)
            end
        end
        v15 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                v15[] += !isequal(v0[v45,v44],v13[v45,v44])
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v18,v3,v12,v2
    end
end)

# block kernel 42
# arguments: ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fde428b374844a538dedeef9c7d1abde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_8e585f51b72a4043800d00a184315858(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        for v41 = 1:v35
            for v42 = 1:v36
                if !isequal(v15[v42,v41],Inf)
                    v0[v42,v41] := v1[v42,v41]
                end
            end
        end
        v16 .= Inf
        for v43 = 1:v35
            for v44 = 1:v36
                if !isequal(v15[v44,v43],Inf)
                    for v45 = 1:v24
                        if !isequal((v15[v44,v43] + v2[v45,v44]),Inf)
                            v16[v45,v43] <<min>>= (v15[v44,v43] + v2[v45,v44])
                        end
                    end
                end
            end
        end
        for v46 = 1:v37
            for v47 = 1:v38
                v3[v47,v46] <<min>>= v16[v47,v46]
            end
        end
        v1 .= Inf
        for v48 = 1:v25
            for v49 = 1:v26
                v1[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v49,v48] >= v4[]),(v3[v49,v48] < v5[])),v3[v49,v48],Inf)
            end
        end
        v17 .= 0
        for v50 = 1:v21
            for v51 = 1:v22
                v17[] += !isequal(v1[v51,v50],v0[v51,v50])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v15,v12,v18,v13,v5,v4,v14,v3
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_nnz#30164 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30125_to_sparse#30163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_to_sparse#30163, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_be581b51447a4ff39f12a2a807ef3cab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v14 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                v14[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
            end
        end
        v15 .= 0
        for v38 = 1:v34
            for v39 = 1:v35
                v15[] += !isequal(v14[v39,v38],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * (finch_size(v14,0) * finch_size(v14,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 45
# arguments: #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_131151ea2b7d4ca584f779c05e9fdfb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_dcaad63def2f4646930e4063507852df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(ifelse(!isequal(v0[v34,v33],v1[v34,v33]),v1[v34,v33],Inf),Inf)
                    v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v34,v33],v1[v34,v33]),v1[v34,v33],Inf)
                end
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 47
# arguments: ##active#30125_stored#30165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0e291bd9ade44f72be0398d0b8c2ccc0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c572788c9dad440daf087d2da4fa2768(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 49
# arguments: ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5b8dad60ce547e9a3fb58025744ed40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket_prev#30086, #D_reached#30113, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v24 = 1
    Finch.@finch_kernel function kernel_03126adb884943a495b251d170801acc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v2[v38,v37] := v1[v38,v37]
                end
            end
        end
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v24
                        if !isequal((v0[v40,v39] + v3[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v3[v41,v40])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v16,v9,v3,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket_prev#30086, #D_reached#30113, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_4f710b21d4b648f4844da859a5d825e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v2[v38,v37] := v1[v38,v37]
                end
            end
        end
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v24
                        if !isequal((v0[v40,v39] + v3[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v3[v41,v40])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v16,v8,v3,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_fcb7bb512a9a4d18af5318cf9a26b4d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
        for v39 = 1:v21
            for v40 = 1:v22
                v0[v40,v39] <<min>>= v1[v40,v39]
            end
        end
        v16 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                v16[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v42,v41] >= v2[]),(v0[v42,v41] < v3[])),v0[v42,v41],Inf)
            end
        end
        v17 .= 0
        for v43 = 1:v37
            for v44 = 1:v38
                v17[] += !isequal(v16[v44,v43],v4[v44,v43])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v9,v16,v4,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 53
# arguments: ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_alt#30166 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_alt#30166, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_645e50f89d28464faec11b6b07e3047d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e73be45a33094ddfabfecf99e1d997be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 55
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#30116 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#30109 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30120 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30120, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v22 = 1
        v31 = 1
        v32 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_6bd2d9925aec4a32b8ad841a367fdfd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
        v12 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                v12[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v36,v35] >= v1[]),(v0[v36,v35] < v2[])),v0[v36,v35],Inf)
            end
        end
        v13 .= Inf
        for v37 = 1:v19
            for v38 = 1:v20
                v13[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v38,v37],v12[v38,v37]),v12[v38,v37],Inf)
            end
        end
        for v39 = 1:v31
            for v40 = 1:v32
                if !isequal(v13[v40,v39],Inf)
                    v3[v40,v39] := v12[v40,v39]
                end
            end
        end
        v14 .= Inf
        for v41 = 1:v31
            for v42 = 1:v32
                if !isequal(v13[v42,v41],Inf)
                    for v43 = 1:v22
                        if !isequal((v13[v42,v41] + v4[v43,v42]),Inf)
                            v14[v43,v41] <<min>>= (v13[v42,v41] + v4[v43,v42])
                        end
                    end
                end
            end
        end
        for v44 = 1:v33
            for v45 = 1:v34
                v0[v45,v44] <<min>>= v14[v45,v44]
            end
        end
        v5[] += 1
        v15 .= 0
        for v46 = 1:v17
            for v47 = 1:v18
                v15[] += Finch.and((v0[v47,v46] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v47,v46],Inf))
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v3,v8,v9,v4,v10,v11,v13,v5,v16,v7,v6,v0
    end
end)

# block kernel 56
# arguments: #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_282fe172c53e41779d2b570786bf1441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                v13[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v33,v32] >= v11[]),(v3[v33,v32] < v12[])),v3[v33,v32],Inf)
            end
        end
        v14 .= 0
        for v34 = 1:v30
            for v35 = 1:v31
                v14[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v6,v13,v7,v8,v9,v10,v1,v15,v2,v12,v11,v0,v3
    end
end)

# block kernel 57
# arguments: #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#30159 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30160 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #init_arg#30159, #init_arg#30160, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = 1
        v21 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v36 = 1
        v37 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_767c25de4d2346e4876b9b309c470cef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
        v15 .= Inf
        for v40 = 1:v36
            for v41 = 1:v37
                if !isequal(v14[v41,v40],Inf)
                    for v42 = 1:v23
                        if !isequal((v14[v41,v40] + v1[v42,v41]),Inf)
                            v15[v42,v40] <<min>>= (v14[v41,v40] + v1[v42,v41])
                        end
                    end
                end
            end
        end
        for v43 = 1:v38
            for v44 = 1:v39
                v2[v44,v43] <<min>>= v15[v44,v43]
            end
        end
        v0 .= Inf
        for v45 = 1:v24
            for v46 = 1:v25
                v0[v46,v45] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v46,v45] >= v3[]),(v2[v46,v45] < v4[])),v2[v46,v45],Inf)
            end
        end
        v16 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                v16[] += !isequal(v0[v48,v47],v14[v48,v47])
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v19,v3,v13,v2
    end
end)

# block kernel 58
# arguments: ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d69b6befe2df4f2e90694c52acc98975(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_4fde20ffa10648628e93a8e448a4607b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
        v16 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                v16[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v43,v42],v1[v43,v42]),v1[v43,v42],Inf)
            end
        end
        for v44 = 1:v38
            for v45 = 1:v39
                if !isequal(v16[v45,v44],Inf)
                    v0[v45,v44] := v1[v45,v44]
                end
            end
        end
        v17 .= Inf
        for v46 = 1:v38
            for v47 = 1:v39
                if !isequal(v16[v47,v46],Inf)
                    for v48 = 1:v25
                        if !isequal((v16[v47,v46] + v2[v48,v47]),Inf)
                            v17[v48,v46] <<min>>= (v16[v47,v46] + v2[v48,v47])
                        end
                    end
                end
            end
        end
        for v49 = 1:v40
            for v50 = 1:v41
                v3[v50,v49] <<min>>= v17[v50,v49]
            end
        end
        v1 .= Inf
        for v51 = 1:v26
            for v52 = 1:v27
                v1[v52,v51] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v52,v51] >= v4[]),(v3[v52,v51] < v5[])),v3[v52,v51],Inf)
            end
        end
        v18 .= 0
        for v53 = 1:v22
            for v54 = 1:v23
                v18[] += !isequal(v1[v54,v53],v0[v54,v53])
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v16,v12,v13,v19,v14,v5,v4,v15,v3
    end
end)

# block kernel 60
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_nnz#30164 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30125_to_sparse#30163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_to_sparse#30163, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_6583843cafaa444baf7be3f5941d6287(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        v16 .= 0
        for v41 = 1:v37
            for v42 = 1:v38
                v16[] += !isequal(v15[v42,v41],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 61
# arguments: #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_6c6ba0a1a0af4ea1ab61bcb3bc4e9058(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
                end
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 62
# arguments: #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_e1c6214883d24d2f853da7a6a38a0b82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                if !isequal(ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
                end
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 63
# arguments: ##active#30125_stored#30165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_28ab2bbdd2214343903c2ace3b958dc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f4f1f83b9a254d16a4badf26bda3e2a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 65
# arguments: ##active#30125_use_dense#30162 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30125_use_dense#30162, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_77adeb61e3e54b37995371a024342bc9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 66
# arguments: #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket_prev#30086, #D_reached#30113, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_c5c5f98db92f40fdbcacfd11cbf3462c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                if !isequal(v0[v43,v42],Inf)
                    for v44 = 1:v25
                        if !isequal((v0[v43,v42] + v3[v44,v43]),Inf)
                            v17[v44,v42] <<min>>= (v0[v43,v42] + v3[v44,v43])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 67
# arguments: ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket_prev#30086, #D_reached#30113, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_b3982f2ed509416db878106970ba0904(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                if !isequal(v0[v43,v42],Inf)
                    for v44 = 1:v25
                        if !isequal((v0[v43,v42] + v3[v44,v43]),Inf)
                            v17[v44,v42] <<min>>= (v0[v43,v42] + v3[v44,v43])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 68
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#30113 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#30086 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#30110 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_dense#30161, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #D_bucket_prev#30086, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30119, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_2276050724bb483e965b85d66c5f46ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
        for v42 = 1:v22
            for v43 = 1:v23
                v0[v43,v42] <<min>>= v1[v43,v42]
            end
        end
        v17 .= Inf
        for v44 = 1:v20
            for v45 = 1:v21
                v17[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v45,v44] >= v2[]),(v0[v45,v44] < v3[])),v0[v45,v44],Inf)
            end
        end
        v18 .= 0
        for v46 = 1:v40
            for v47 = 1:v41
                v18[] += !isequal(v17[v47,v46],v4[v47,v46])
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v5,v6,v7,v8,v9,v17,v4,v10,v11,v12,v13,v14,v19,v15,v3,v2,v16,v0
    end
end)

# block kernel 69
# arguments: ##active#30125_in_dense#30161 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30125_in_alt#30166 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30125_alt#30158, ##active#30125_in_alt#30166, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_90b60121e3f54c2cb8c93f9da88cc80d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 70
# arguments: ##active#30125_alt#30158 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #hi#30112, #lo#30111, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2fab6ce55e034628a5c5e07c1f96900f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 71
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#30111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#30112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2347a1cb420e41aab4fea2d74181ecae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),v0[v31,v30],Inf)
            end
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 72
# arguments: ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_nnz#30173 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30127_use_dense#30171 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30127_to_sparse#30172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_to_sparse#30172, ##active#30127_use_dense#30171, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_743fcf2ed8384b93877d8801a74313f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
        v10 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v1[v31,v30]),v1[v31,v30],Inf)
            end
        end
        v11 .= 0
        for v32 = 1:v28
            for v33 = 1:v29
                v11[] += !isequal(v10[v33,v32],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 73
# arguments: #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_use_dense#30171 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_use_dense#30171, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_097183169ebf41f6ab4aed0a37a5bcef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
                end
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 74
# arguments: ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_065ae6ef5aa0451a80f4398041d1e9e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf),Inf)
                    v10[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
                end
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 75
# arguments: ##active#30127_stored#30174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_use_dense#30171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_use_dense#30171, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a5036468e8e94393bdffce72cdd12912(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 76
# arguments: ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_use_dense#30171 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_use_dense#30171, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2f07362549924abbb5a28378870b97d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 77
# arguments: ##active#30127_use_dense#30171 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, ##active#30127_use_dense#30171, #D_bucket#30085, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2e641353fef1465ca7fb91e674f2d3dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 78
# arguments: #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#30116 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_reached_heavy#30116, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_4c84306679e743eb8b97cbd24487942f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],Inf)
                    v2[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v13
            for v34 = 1:v14
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v0[v34,v33] + v3[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v0[v34,v33] + v3[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v12,v3,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 79
# arguments: ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#30085 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#30116 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #D_reached_heavy#30116, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_31bcbf66cf004aa5bbe134bcf27dc80d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],Inf)
                    v2[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v13
            for v34 = 1:v14
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v0[v34,v33] + v3[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v0[v34,v33] + v3[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 80
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#30116 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#30108 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#30084 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#30083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#30085_prev#30126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_alt#30167 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#30094 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#30091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30125 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#30109 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30120 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#30085_prev#30126, ##active#30127_alt#30167, ##active#30127_in_dense#30170, #G_H#30094, #G_L#30091, #active#30125, #active#30127, #bucket#30108, #condition#30120, #delta#30083, #start#30084, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d7c576e639be491d92241066d9f25f5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v16
            for v31 = 1:v17
                v0[v31,v30] <<min>>= v1[v31,v30]
            end
        end
        v2[] += 1
        v12 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                v12[] += Finch.and((v0[v33,v32] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v33,v32],Inf))
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v5,v6,v7,v8,v9,v10,v11,v2,v13,v4,v3,v0
    end
end)

# block kernel 81
# arguments: ##active#30127_in_dense#30170 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30127_in_alt#30175 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30127_in_alt#30175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80a33f77497f4905aa0084438f459442(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 82
# arguments: ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#30239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #changed#30239, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bd40bba881814dd2bc1a79c64523e462(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v6,v4,v5
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30138 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30139 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_prev#30128, #init_arg#30138, #init_arg#30139, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_2cabfbbe1a1b4b8eb00e551c0fce8ab6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6 .= Inf
        for v15 = 1:v9
            for v16 = 1:v10
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v6,v7,v8,v0,v5
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30177 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30178 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_prev#30128, #init_arg#30177, #init_arg#30178, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v12 = 1
        v14 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0ab2a616fa4b42f59c16f351627b3b28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v19,v20)
        v8 .= Inf
        for v21 = 1:v11
            for v22 = 1:v12
                if !isequal(v0[v22,v21],Inf)
                    for v23 = 1:v14
                        v8[v23,v21] <<min>>= (v0[v22,v21] + v1[v23,v22])
                    end
                end
            end
        end
        for v24 = 1:v19
            for v25 = 1:v20
                v0[v25,v24] <<min>>= v8[v25,v24]
            end
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v4,v5,v6,v7,v9,v10,v0,v1
    end
end)

# block kernel 85
# arguments: ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#30216 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_prev#30128, #changed#30216, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9fb0cb0eb03e414891bcd99181383a27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v8,v1,v2,v3,v4,v5,v9,v6,v7
    end
end)

# block kernel 86
# arguments: #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#30185 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_prev#30128, #active#30129, #changed#30185, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v17 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d5777213e5b44d1cb58c3ef17979e4a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v20,v21,v22,v23)
        v9 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v9[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf)
            end
        end
        for v26 = 1:v20
            for v27 = 1:v21
                if !isequal(v9[v27,v26],Inf)
                    v0[v27,v26] := v1[v27,v26]
                end
            end
        end
        v10 .= Inf
        for v28 = 1:v20
            for v29 = 1:v21
                if !isequal(v9[v29,v28],Inf)
                    for v30 = 1:v17
                        v10[v30,v28] <<min>>= (v9[v29,v28] + v2[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v22
            for v32 = 1:v23
                v1[v32,v31] <<min>>= v10[v32,v31]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v3,v4,v5,v6,v7,v8,v0,v9,v11,v1,v10,v2
    end
end)

# block kernel 87
# arguments: ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_d31a89f822c943bbada78b992a6d7701(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v11 .= Inf
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(v0[v44,v43],Inf)
                    v11[v44,v43] <<Finch.initwrite(Inf)>>= v0[v44,v43]
                end
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v1[]
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= v2[]
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= v3[]
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v4[]
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v5[]
        v17 .= Inf
        for v45 = 1:v23
            for v46 = 1:v24
                v17[v46,v45] <<Finch.initwrite(Inf)>>= v6[v46,v45]
            end
        end
        v18 .= Inf
        for v47 = 1:v25
            for v48 = 1:v26
                v18[v48,v47] <<Finch.initwrite(Inf)>>= v7[v48,v47]
            end
        end
        v19 .= Inf
        for v49 = 1:v27
            for v50 = 1:v28
                v19[v50,v49] <<Finch.initwrite(Inf)>>= v8[v50,v49]
            end
        end
        v20 .= Inf
        for v51 = 1:v29
            for v52 = 1:v30
                v20[v52,v51] <<Finch.initwrite(Inf)>>= v9[v52,v51]
            end
        end
        return v11,v12,v13,v14,v15,v16,v17,v0,v1,v2,v18,v3,v4,v20,v6,v19,v7,v8,v10
    end
end)

# block kernel 88
# arguments: #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_6e90f63c741e40499ee2e41904da672c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        v16 .= 0
        for v41 = 1:v37
            for v42 = 1:v38
                v16[] += !isequal(v15[v42,v41],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v18,v17,v12,v0,v13,v15,v1,v14
    end
end)

# block kernel 89
# arguments: #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8cbaf646f1924db3ac9cf03ef2d0d414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                if !isequal(v0[v40,v39],Inf)
                    v18[v40,v39] <<Finch.initwrite(Inf)>>= v0[v40,v39]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17
    end
end)

# block kernel 90
# arguments: #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_to_sparse#30181, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9dcf66ab205f43d9b45f001f6cda3b26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(ifelse(!isequal(v0[v38,v37],v1[v38,v37]),v1[v38,v37],Inf),Inf)
                    v16[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v38,v37],v1[v38,v37]),v1[v38,v37],Inf)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v0,v13,v14,v1,v15
    end
end)

# block kernel 91
# arguments: ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_509b11fe5c034c15a2d17133f0563d03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0,v11,v18,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 92
# arguments: ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_07bfa3004aff4d8a9317e04bfa5edc1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v18[v40,v39] <<Finch.initwrite(Inf)>>= v0[v40,v39]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v18,v16,v17
    end
end)

# block kernel 93
# arguments: ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e6bec51a27824f01a6735cd89e64c8c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 94
# arguments: #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_30e448eb2fa74d3fbfdbd6b60e2d2beb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v28)
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(v0[v44,v43],Inf)
                    v2[v44,v43] := v1[v44,v43]
                end
            end
        end
        v20 .= Inf
        for v45 = 1:v21
            for v46 = 1:v22
                if !isequal(v0[v46,v45],Inf)
                    for v47 = 1:v28
                        v20[v47,v45] <<min>>= (v0[v46,v45] + v3[v47,v46])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v2,v19,v0,v1,v20,v3
    end
end)

# block kernel 95
# arguments: ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#30129_alt#30176_prev#30186, ###active#30129_in_dense#30179_prev#30190, ###active#30129_nnz#30182_prev#30192, ###active#30129_stored#30183_prev#30194, ###active#30129_to_sparse#30181_prev#30196, ###active#30129_use_dense#30180_prev#30198, ##D_prev#30128_prev#30200, ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_prev#30204, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_new_prev#30212, #D_prev#30128, #D_prev#30208, #active#30129, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_55924521dc58464eb208d242a7e28805(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v28)
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(v0[v44,v43],Inf)
                    v2[v44,v43] := v1[v44,v43]
                end
            end
        end
        v20 .= Inf
        for v45 = 1:v21
            for v46 = 1:v22
                if !isequal(v0[v46,v45],Inf)
                    for v47 = 1:v28
                        v20[v47,v45] <<min>>= (v0[v46,v45] + v3[v47,v46])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v2,v18,v19,v1,v20,v3
    end
end)

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_alt#30176 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_prev#30186 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_in_dense#30179_prev#30190 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_nnz#30182 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#30129_nnz#30182_prev#30192 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30129_stored#30183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#30129_stored#30183_prev#30194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30129_to_sparse#30181 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_to_sparse#30181_prev#30196 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_use_dense#30180 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_prev#30198 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30128 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30128_prev#30200 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30129 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_prev#30204 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30208 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#30212 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#30129_alt#30176_changed#30189 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_in_dense#30179_changed#30191 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_nnz#30182_changed#30193 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_stored#30183_changed#30195 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_to_sparse#30181_changed#30197 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#30129_use_dense#30180_changed#30199 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30128_changed#30203 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30129_changed#30207 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#30211 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#30215 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#30185 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30129_alt#30176, ##active#30129_in_dense#30179, ##active#30129_nnz#30182, ##active#30129_stored#30183, ##active#30129_to_sparse#30181, ##active#30129_use_dense#30180, #D_prev#30128, #active#30129, #changed#30185, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v40 = 1
        v41 = 1
        v44 = 1
        v45 = 1
    Finch.@finch_kernel function kernel_b41b4ff147e248c984e9bb53d6025713(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v40,v41,v44,v45)
        for v54 = 1:v34
            for v55 = 1:v35
                v0[v55,v54] <<min>>= v1[v55,v54]
            end
        end
        v21 .= false
        for v56 = 1:v36
            for v57 = 1:v37
                v21[] |= !isequal(v2[v57,v56],v3[v57,v56])
            end
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !isequal(v4[],v5[])
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !isequal(v6[],v7[])
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !isequal(v8[],v9[])
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !isequal(v10[],v11[])
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= !isequal(v12[],v13[])
        v27 .= false
        for v58 = 1:v40
            for v59 = 1:v41
                v27[] |= !isequal(v14[v59,v58],v15[v59,v58])
            end
        end
        v28 .= false
        for v60 = 1:v44
            for v61 = 1:v45
                v28[] |= !isequal(v16[v61,v60],v17[v61,v60])
            end
        end
        v29 .= false
        for v62 = 1:v32
            for v63 = 1:v33
                v29[] |= !isequal(v0[v63,v62],v18[v63,v62])
            end
        end
        v30 .= false
        for v64 = 1:v34
            for v65 = 1:v35
                v30[] |= !isequal(v1[v65,v64],v19[v65,v64])
            end
        end
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v21[],v22[]),v23[]),v24[]),v25[]),v26[]),v27[]),v28[]),v29[]),v30[])
        return v2,v4,v6,v8,v10,v12,v14,v16,v31,v0,v1,v20
    end
end)

# block kernel 97
# arguments: ##active#30129_in_dense#30179 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30129_in_alt#30184 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30129_in_alt#30184, D
# reuses kernel_80a33f77497f4905aa0084438f459442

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
    local D, _ok_30122, _condition_30123, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _delta_30083, _start_30084, _init_arg_30087, _init_arg_30088, _D_bucket_30085, _ok_30097, _condition_30121, _bucket_30098, _remaining_30099, _condition_30107, _init_arg_30130, _init_arg_30131, _active_30124, _lo_30101, _hi_30102, _count_30100, _condition_30106, _D_bucket_prev_30086, _D_reached_30103, _init_arg_30141, _init_arg_30142, __active_30124_alt_30140, __active_30124_in_dense_30143, __active_30124_nnz_30146, __active_30124_use_dense_30144, __active_30124_to_sparse_30145, __active_30124_stored_30147, __active_30124_in_alt_30148, _G_L_30091, _G_H_30094, _bucket_30108, _remaining_30109, _condition_30120, _lo_30111, _hi_30112, _count_30110, _condition_30119, _init_arg_30134, _init_arg_30135, _active_30125, _D_reached_30113, _init_arg_30150, _init_arg_30151, __active_30125_alt_30149, __active_30125_in_dense_30152, __active_30125_nnz_30155, __active_30125_use_dense_30153, __active_30125_to_sparse_30154, __active_30125_stored_30156, __active_30125_in_alt_30157, __D_bucket_30085_prev_30126, _init_arg_30136, _init_arg_30137, _active_30127, _D_reached_heavy_30116, _init_arg_30132, _init_arg_30133, _init_arg_30168, _init_arg_30169, __active_30127_alt_30167, __active_30127_in_dense_30170, _init_arg_30159, _init_arg_30160, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30125_nnz_30164, __active_30125_use_dense_30162, __active_30125_to_sparse_30163, __active_30125_stored_30165, __active_30125_in_alt_30166, __active_30127_nnz_30173, __active_30127_use_dense_30171, __active_30127_to_sparse_30172, __active_30127_stored_30174, __active_30127_in_alt_30175, _changed_30239, _D_prev_30128, _init_arg_30138, _init_arg_30139, _active_30129, D_new, _init_arg_30177, _init_arg_30178, __active_30129_alt_30176, __active_30129_in_dense_30179, _changed_30216, _changed_30185, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_prev_30204, _D_prev_30208, _D_new_prev_30212, ___active_30129_alt_30176_changed_30189, ___active_30129_in_dense_30179_changed_30191, ___active_30129_nnz_30182_changed_30193, ___active_30129_stored_30183_changed_30195, ___active_30129_to_sparse_30181_changed_30197, ___active_30129_use_dense_30180_changed_30199, __D_prev_30128_changed_30203, __active_30129_changed_30207, _D_changed_30211, _D_new_changed_30215, __active_30129_in_alt_30184
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_30122 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_30123 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _condition_30123, D, G, ) = kernel_983b6d2ed6fc414885eba89c4576f60d(S, G, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, D, _ok_30122, _condition_30123, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_30122 = glam_release!(_ok_30122, glam_args)
    if _condition_30123[]
        _condition_30123 = glam_release!(_condition_30123, glam_args)
        _delta_30083 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_30084 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_30087 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_30088 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_30083, _init_arg_30087, _init_arg_30088, _start_30084, D, G, ) = kernel_bd050576b6ee4bc49330376f95ec8dc9(D, G, _delta_30083, _start_30084, _init_arg_30087, _init_arg_30088, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_30085 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30087[]) * Int(_init_arg_30088[]))), Int(_init_arg_30088[])), Int(_init_arg_30087[])))
        _init_arg_30087 = glam_release!(_init_arg_30087, glam_args)
        _init_arg_30088 = glam_release!(_init_arg_30088, glam_args)
        _ok_30097 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_30121 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_30085, _condition_30121, _delta_30083, _start_30084, D, G, ) = kernel_c9a80110572c48b8a996b2d6ac9a8f0b(G, _delta_30083, _D_bucket_30085, _start_30084, D, _ok_30097, _condition_30121, finch_size(G, 0), finch_size(G, 1))
        _ok_30097 = glam_release!(_ok_30097, glam_args)
        if _condition_30121[]
            _condition_30121 = glam_release!(_condition_30121, glam_args)
            _bucket_30098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_30099 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_30107 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_30130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_30131 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_30098, _condition_30107, _delta_30083, _init_arg_30130, _init_arg_30131, _start_30084, D, G, ) = kernel_e0fd646ef84a4231b859812c6d2472c3(_D_bucket_30085, _delta_30083, _start_30084, D, G, _bucket_30098, _remaining_30099, _condition_30107, _init_arg_30130, _init_arg_30131)
            _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
            _remaining_30099 = glam_release!(_remaining_30099, glam_args)
            _active_30124 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30130[]) * Int(_init_arg_30131[]))), Int(_init_arg_30131[])), Int(_init_arg_30130[])))
            _init_arg_30130 = glam_release!(_init_arg_30130, glam_args)
            _init_arg_30131 = glam_release!(_init_arg_30131, glam_args)
            while _condition_30107[]
                _condition_30107 = glam_release!(_condition_30107, glam_args)
                _lo_30101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_30102 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_30100 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_30106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_30085, _active_30124, _bucket_30098, _condition_30106, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_bf1c9c2aa50949cc87f552f7273a1435(_start_30084, _bucket_30098, _delta_30083, D, _active_30124, G, _lo_30101, _hi_30102, _D_bucket_30085, _count_30100, _condition_30106, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                _count_30100 = glam_release!(_count_30100, glam_args)
                while _condition_30106[]
                    _condition_30106 = glam_release!(_condition_30106, glam_args)
                    _D_bucket_prev_30086 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                    _D_reached_30103 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                    _count_30100 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_30106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_30141 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_30142 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_bucket_prev_30086, _D_bucket_30085 = _D_bucket_30085, _D_bucket_prev_30086
                    (_D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _condition_30106, _delta_30083, _hi_30102, _init_arg_30141, _init_arg_30142, _lo_30101, _start_30084, D, G, ) = kernel_5b5799b1af714fb1af262bfb93197a65(_D_bucket_30085, G, D, _lo_30101, _hi_30102, _active_30124, _bucket_30098, _delta_30083, _start_30084, _D_bucket_prev_30086, _D_reached_30103, _count_30100, _condition_30106, _init_arg_30141, _init_arg_30142, finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_reached_30103, 0), finch_size(_D_reached_30103, 1))
                    _D_reached_30103 = glam_release!(_D_reached_30103, glam_args)
                    _count_30100 = glam_release!(_count_30100, glam_args)
                    __active_30124_alt_30140 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30141[]) * Int(_init_arg_30142[]))), Int(_init_arg_30142[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30141[]) + 1)), zeros(Bool, Int(_init_arg_30141[]) * Int(_init_arg_30142[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30141[])))
                    _init_arg_30141 = glam_release!(_init_arg_30141, glam_args)
                    _init_arg_30142 = glam_release!(_init_arg_30142, glam_args)
                    __active_30124_in_dense_30143 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_30124_alt_30140, __active_30124_in_dense_30143, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _condition_30106, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_cf3beb84dc244ab38557f3506c26aa91(__active_30124_alt_30140, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _condition_30106, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, __active_30124_in_dense_30143)
                    while _condition_30106[]
                        _condition_30106 = glam_release!(_condition_30106, glam_args)
                        _active_30124 = glam_release!(_active_30124, glam_args)
                        _active_30124 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                        _D_reached_30103 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                        _count_30100 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_30106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_30124_alt_30140, __active_30124_in_dense_30143, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _condition_30106, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_3ec275c977e34a48a0e65fc67edd9525(_D_bucket_prev_30086, _D_bucket_30085, G, D, _lo_30101, _hi_30102, __active_30124_alt_30140, __active_30124_in_dense_30143, _bucket_30098, _delta_30083, _start_30084, _active_30124, _D_reached_30103, _count_30100, _condition_30106, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_30124, 0), finch_size(_active_30124, 1), finch_size(_D_reached_30103, 0), finch_size(_D_reached_30103, 1))
                        _D_reached_30103 = glam_release!(_D_reached_30103, glam_args)
                        _count_30100 = glam_release!(_count_30100, glam_args)
                        while _condition_30106[]
                            _condition_30106 = glam_release!(_condition_30106, glam_args)
                            if __active_30124_in_dense_30143[]
                                __active_30124_in_dense_30143 = glam_release!(__active_30124_in_dense_30143, glam_args)
                                _active_30124 = glam_release!(_active_30124, glam_args)
                                _active_30124 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                __active_30124_nnz_30146 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_30124_use_dense_30144 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_30124_to_sparse_30145 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_30124_alt_30140, __active_30124_to_sparse_30145, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_9845a2bebf0e405689ea489b50ab16c7(_D_bucket_prev_30086, _D_bucket_30085, __active_30124_alt_30140, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, _active_30124, __active_30124_nnz_30146, __active_30124_use_dense_30144, __active_30124_to_sparse_30145, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_active_30124, 0), finch_size(_active_30124, 1))
                                __active_30124_nnz_30146 = glam_release!(__active_30124_nnz_30146, glam_args)
                                if __active_30124_to_sparse_30145[]
                                    __active_30124_to_sparse_30145 = glam_release!(__active_30124_to_sparse_30145, glam_args)
                                    __active_30124_alt_30140 = glam_release!(__active_30124_alt_30140, glam_args)
                                    __active_30124_alt_30140 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30124, 0), finch_size(_active_30124, 1), ))
                                    (__active_30124_alt_30140, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_47b79bec5d5c47199ee8d874cf0d00e9(_active_30124, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, __active_30124_alt_30140, finch_size(_active_30124, 0), finch_size(_active_30124, 1))
                                else
                                    __active_30124_to_sparse_30145 = glam_release!(__active_30124_to_sparse_30145, glam_args)
                                end
                            else
                                __active_30124_in_dense_30143 = glam_release!(__active_30124_in_dense_30143, glam_args)
                                __active_30124_alt_30140 = glam_release!(__active_30124_alt_30140, glam_args)
                                __active_30124_alt_30140 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                (__active_30124_alt_30140, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_fde2923ad4854c94aad5b424e9b6a8f7(_D_bucket_prev_30086, _D_bucket_30085, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, __active_30124_alt_30140, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1))
                                __active_30124_stored_30147 = glam_dimension_size(__active_30124_alt_30140, 1)
                                __active_30124_use_dense_30144 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_30124_alt_30140, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_0d0b28e597d1468db4b9827d9dda7dae(__active_30124_stored_30147, __active_30124_alt_30140, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, __active_30124_use_dense_30144)
                                __active_30124_stored_30147 = glam_release!(__active_30124_stored_30147, glam_args)
                                if __active_30124_use_dense_30144[]
                                    _active_30124 = glam_release!(_active_30124, glam_args)
                                    _active_30124 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30124_alt_30140, 0), finch_size(__active_30124_alt_30140, 1), ))
                                    (__active_30124_alt_30140, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_beef29ba31704e6eafb078ea9d7d0812(__active_30124_alt_30140, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, _active_30124, finch_size(__active_30124_alt_30140, 0), finch_size(__active_30124_alt_30140, 1))
                                end
                            end
                            __active_30124_in_dense_30143 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_30124_alt_30140, __active_30124_in_dense_30143, __active_30124_use_dense_30144, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_97aa65fa046544fb848023932b0492ef(__active_30124_use_dense_30144, __active_30124_alt_30140, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, __active_30124_in_dense_30143)
                            if __active_30124_use_dense_30144[]
                                __active_30124_use_dense_30144 = glam_release!(__active_30124_use_dense_30144, glam_args)
                                _D_reached_30103 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30124, 0), finch_size(G, 1), ))
                                (__active_30124_alt_30140, __active_30124_in_dense_30143, _D_bucket_prev_30086, _D_reached_30103, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_0f498c725420498998dc480be2d0c7cf(_active_30124, _D_bucket_30085, _D_bucket_prev_30086, G, __active_30124_alt_30140, __active_30124_in_dense_30143, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, _D_reached_30103, finch_size(_active_30124, 0), finch_size(_active_30124, 1), finch_size(G, 1))
                                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                            else
                                __active_30124_use_dense_30144 = glam_release!(__active_30124_use_dense_30144, glam_args)
                                _D_reached_30103 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_30124_alt_30140, 0), finch_size(G, 1), ))
                                (__active_30124_alt_30140, __active_30124_in_dense_30143, _D_bucket_prev_30086, _D_reached_30103, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_25f02a3bf6c148178e5e551e82ca01ff(__active_30124_alt_30140, _D_bucket_30085, _D_bucket_prev_30086, G, __active_30124_in_dense_30143, _active_30124, _bucket_30098, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, _D_reached_30103, finch_size(__active_30124_alt_30140, 0), finch_size(__active_30124_alt_30140, 1), finch_size(G, 1))
                                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                            end
                            _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_30100 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_30106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_30124_alt_30140, __active_30124_in_dense_30143, _D_bucket_30085, _D_bucket_prev_30086, _active_30124, _bucket_30098, _condition_30106, _delta_30083, _hi_30102, _lo_30101, _start_30084, D, G, ) = kernel_1abd3872a4cd48cc903b38be93440996(D, _D_reached_30103, _lo_30101, _hi_30102, _D_bucket_prev_30086, __active_30124_alt_30140, __active_30124_in_dense_30143, _active_30124, _bucket_30098, _delta_30083, _start_30084, G, _D_bucket_30085, _count_30100, _condition_30106, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_30103, 0), finch_size(_D_reached_30103, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                            _D_reached_30103 = glam_release!(_D_reached_30103, glam_args)
                            _count_30100 = glam_release!(_count_30100, glam_args)
                        end
                        _condition_30106 = glam_release!(_condition_30106, glam_args)
                        break
                    end
                    _condition_30106 = glam_release!(_condition_30106, glam_args)
                    __active_30124_in_alt_30148 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_30124_alt_30140, __active_30124_in_alt_30148, _active_30124, _bucket_30098, _delta_30083, _start_30084, D, G, ) = kernel_1f70d94c81ad4feda19f2df9344338f3(__active_30124_in_dense_30143, __active_30124_alt_30140, _active_30124, _bucket_30098, _delta_30083, _start_30084, D, G, __active_30124_in_alt_30148)
                    __active_30124_in_dense_30143 = glam_release!(__active_30124_in_dense_30143, glam_args)
                    _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                    _D_bucket_prev_30086 = glam_release!(_D_bucket_prev_30086, glam_args)
                    _hi_30102 = glam_release!(_hi_30102, glam_args)
                    _lo_30101 = glam_release!(_lo_30101, glam_args)
                    if __active_30124_in_alt_30148[]
                        __active_30124_in_alt_30148 = glam_release!(__active_30124_in_alt_30148, glam_args)
                        _active_30124 = glam_release!(_active_30124, glam_args)
                        _active_30124 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30124_alt_30140, 0), finch_size(__active_30124_alt_30140, 1), ))
                        (_active_30124, _bucket_30098, _delta_30083, _start_30084, D, G, ) = kernel_07b5b9a8843d4807822c28bcc985b7e9(__active_30124_alt_30140, _bucket_30098, _delta_30083, _start_30084, D, G, _active_30124, finch_size(__active_30124_alt_30140, 0), finch_size(__active_30124_alt_30140, 1))
                        __active_30124_alt_30140 = glam_release!(__active_30124_alt_30140, glam_args)
                    else
                        __active_30124_in_alt_30148 = glam_release!(__active_30124_in_alt_30148, glam_args)
                        __active_30124_alt_30140 = glam_release!(__active_30124_alt_30140, glam_args)
                    end
                    break
                end
                _condition_30106 = glam_release!(_condition_30106, glam_args)
                _remaining_30099 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_30107 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_30124, _bucket_30098, _condition_30107, _delta_30083, _start_30084, D, G, ) = kernel_62e68f3576d74364b5ae3f203c536563(_bucket_30098, D, _start_30084, _delta_30083, _active_30124, G, _remaining_30099, _condition_30107, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                _hi_30102 = glam_release!(_hi_30102, glam_args)
                _lo_30101 = glam_release!(_lo_30101, glam_args)
                _remaining_30099 = glam_release!(_remaining_30099, glam_args)
            end
            _condition_30107 = glam_release!(_condition_30107, glam_args)
            _active_30124 = glam_release!(_active_30124, glam_args)
            _bucket_30098 = glam_release!(_bucket_30098, glam_args)
            _delta_30083 = glam_release!(_delta_30083, glam_args)
            _start_30084 = glam_release!(_start_30084, glam_args)
        else
            _condition_30121 = glam_release!(_condition_30121, glam_args)
            _G_L_30091 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_30094 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_30108 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_30109 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_30120 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_30094, _G_L_30091, _bucket_30108, _condition_30120, _delta_30083, _start_30084, D, ) = kernel_69fc80b6c93d47639f528a5585dd0ca1(_delta_30083, G, _start_30084, D, _G_L_30091, _G_H_30094, _bucket_30108, _remaining_30109, _condition_30120, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
            _remaining_30109 = glam_release!(_remaining_30109, glam_args)
            while _condition_30120[]
                _condition_30120 = glam_release!(_condition_30120, glam_args)
                _lo_30111 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_30112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_30085, _G_H_30094, _G_L_30091, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_1a8a6c3c084e4bd4a88e2e6e51ec1ece(_start_30084, _bucket_30108, _delta_30083, D, _G_H_30094, _G_L_30091, _lo_30111, _hi_30112, _D_bucket_30085, _count_30110, _condition_30119, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                _count_30110 = glam_release!(_count_30110, glam_args)
                while _condition_30119[]
                    _condition_30119 = glam_release!(_condition_30119, glam_args)
                    _D_bucket_prev_30086 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                    _init_arg_30134 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_30135 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _init_arg_30134, _init_arg_30135, _lo_30111, _start_30084, D, ) = kernel_8e3d1521048f432fa2446640249c1df7(_D_bucket_30085, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_bucket_prev_30086, _init_arg_30134, _init_arg_30135, finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                    _active_30125 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30134[]) * Int(_init_arg_30135[]))), Int(_init_arg_30135[])), Int(_init_arg_30134[])))
                    _init_arg_30134 = glam_release!(_init_arg_30134, glam_args)
                    _init_arg_30135 = glam_release!(_init_arg_30135, glam_args)
                    _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                    _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_30150 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_30151 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _init_arg_30150, _init_arg_30151, _lo_30111, _start_30084, D, ) = kernel_3ac61056bc134ef7a6c3f6bb4a95342f(_D_bucket_30085, _G_L_30091, D, _lo_30111, _hi_30112, _D_bucket_prev_30086, _active_30125, _G_H_30094, _bucket_30108, _delta_30083, _start_30084, _D_reached_30113, _count_30110, _condition_30119, _init_arg_30150, _init_arg_30151, finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_L_30091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1))
                    _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                    _active_30125 = glam_release!(_active_30125, glam_args)
                    _count_30110 = glam_release!(_count_30110, glam_args)
                    __active_30125_alt_30149 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30150[]) * Int(_init_arg_30151[]))), Int(_init_arg_30151[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30150[]) + 1)), zeros(Bool, Int(_init_arg_30150[]) * Int(_init_arg_30151[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30150[])))
                    _init_arg_30150 = glam_release!(_init_arg_30150, glam_args)
                    _init_arg_30151 = glam_release!(_init_arg_30151, glam_args)
                    __active_30125_in_dense_30152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_30125_alt_30149, __active_30125_in_dense_30152, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_0310235b311f418d8ae7fc6c5180818f(__active_30125_alt_30149, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_dense_30152)
                    while _condition_30119[]
                        _condition_30119 = glam_release!(_condition_30119, glam_args)
                        _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                        _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                        _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_30125_alt_30149, __active_30125_in_dense_30152, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_0bc1f76d67404c69bfd08581d698f4fb(_D_bucket_prev_30086, _D_bucket_30085, _G_L_30091, D, _lo_30111, _hi_30112, __active_30125_alt_30149, __active_30125_in_dense_30152, _G_H_30094, _bucket_30108, _delta_30083, _start_30084, _active_30125, _D_reached_30113, _count_30110, _condition_30119, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_L_30091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_30125, 0), finch_size(_active_30125, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1))
                        _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                        _count_30110 = glam_release!(_count_30110, glam_args)
                        while _condition_30119[]
                            _condition_30119 = glam_release!(_condition_30119, glam_args)
                            if __active_30125_in_dense_30152[]
                                __active_30125_in_dense_30152 = glam_release!(__active_30125_in_dense_30152, glam_args)
                                _active_30125 = glam_release!(_active_30125, glam_args)
                                _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                __active_30125_nnz_30155 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_30125_use_dense_30153 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_30125_to_sparse_30154 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_30125_alt_30149, __active_30125_to_sparse_30154, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_e0b22e53d19d4581bea0f79e6210648d(_D_bucket_prev_30086, _D_bucket_30085, __active_30125_alt_30149, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, __active_30125_nnz_30155, __active_30125_use_dense_30153, __active_30125_to_sparse_30154, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_active_30125, 0), finch_size(_active_30125, 1))
                                __active_30125_nnz_30155 = glam_release!(__active_30125_nnz_30155, glam_args)
                                if __active_30125_to_sparse_30154[]
                                    __active_30125_to_sparse_30154 = glam_release!(__active_30125_to_sparse_30154, glam_args)
                                    __active_30125_alt_30149 = glam_release!(__active_30125_alt_30149, glam_args)
                                    __active_30125_alt_30149 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30125, 0), finch_size(_active_30125, 1), ))
                                    (__active_30125_alt_30149, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_95f2dc932ae548c9bff5e535685dcb88(_active_30125, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_alt_30149, finch_size(_active_30125, 0), finch_size(_active_30125, 1))
                                else
                                    __active_30125_to_sparse_30154 = glam_release!(__active_30125_to_sparse_30154, glam_args)
                                end
                            else
                                __active_30125_in_dense_30152 = glam_release!(__active_30125_in_dense_30152, glam_args)
                                __active_30125_alt_30149 = glam_release!(__active_30125_alt_30149, glam_args)
                                __active_30125_alt_30149 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                (__active_30125_alt_30149, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_59676d0703ce4eb9b7c4ba396b7243e9(_D_bucket_prev_30086, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_alt_30149, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1))
                                __active_30125_stored_30156 = glam_dimension_size(__active_30125_alt_30149, 1)
                                __active_30125_use_dense_30153 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_30125_alt_30149, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_fc7e768f22a746508acd8d54c6933635(__active_30125_stored_30156, __active_30125_alt_30149, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_use_dense_30153)
                                __active_30125_stored_30156 = glam_release!(__active_30125_stored_30156, glam_args)
                                if __active_30125_use_dense_30153[]
                                    _active_30125 = glam_release!(_active_30125, glam_args)
                                    _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30125_alt_30149, 0), finch_size(__active_30125_alt_30149, 1), ))
                                    (__active_30125_alt_30149, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_35b1be2db557483ea58813e375c7879b(__active_30125_alt_30149, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, finch_size(__active_30125_alt_30149, 0), finch_size(__active_30125_alt_30149, 1))
                                end
                            end
                            __active_30125_in_dense_30152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_30125_alt_30149, __active_30125_in_dense_30152, __active_30125_use_dense_30153, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_5b74c2b41d6646fbbb38c95746bf231e(__active_30125_use_dense_30153, __active_30125_alt_30149, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_dense_30152)
                            if __active_30125_use_dense_30153[]
                                __active_30125_use_dense_30153 = glam_release!(__active_30125_use_dense_30153, glam_args)
                                _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30125, 0), finch_size(_G_L_30091, 1), ))
                                (__active_30125_alt_30149, __active_30125_in_dense_30152, _D_bucket_prev_30086, _D_reached_30113, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_7df5d134cb1d45d1a981e8fc0c523882(_active_30125, _D_bucket_30085, _D_bucket_prev_30086, _G_L_30091, __active_30125_alt_30149, __active_30125_in_dense_30152, _G_H_30094, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_reached_30113, finch_size(_active_30125, 0), finch_size(_active_30125, 1), finch_size(_G_L_30091, 1))
                                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                            else
                                __active_30125_use_dense_30153 = glam_release!(__active_30125_use_dense_30153, glam_args)
                                _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_30125_alt_30149, 0), finch_size(_G_L_30091, 1), ))
                                (__active_30125_alt_30149, __active_30125_in_dense_30152, _D_bucket_prev_30086, _D_reached_30113, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_a52b386a12ac45deb4b2423c2588e87a(__active_30125_alt_30149, _D_bucket_30085, _D_bucket_prev_30086, _G_L_30091, __active_30125_in_dense_30152, _G_H_30094, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_reached_30113, finch_size(__active_30125_alt_30149, 0), finch_size(__active_30125_alt_30149, 1), finch_size(_G_L_30091, 1))
                                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                            end
                            _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_30125_alt_30149, __active_30125_in_dense_30152, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_0da656666b594b3bafa550dead3a8e15(D, _D_reached_30113, _lo_30111, _hi_30112, _D_bucket_prev_30086, __active_30125_alt_30149, __active_30125_in_dense_30152, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _start_30084, _D_bucket_30085, _count_30110, _condition_30119, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                            _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                            _count_30110 = glam_release!(_count_30110, glam_args)
                        end
                        _condition_30119 = glam_release!(_condition_30119, glam_args)
                        break
                    end
                    _condition_30119 = glam_release!(_condition_30119, glam_args)
                    __active_30125_in_alt_30157 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_30125_in_alt_30157, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_143c948a9fe44a929de294146bfa42d7(__active_30125_in_dense_30152, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_alt_30157)
                    __active_30125_alt_30149 = glam_release!(__active_30125_alt_30149, glam_args)
                    __active_30125_in_dense_30152 = glam_release!(__active_30125_in_dense_30152, glam_args)
                    _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                    _D_bucket_prev_30086 = glam_release!(_D_bucket_prev_30086, glam_args)
                    _active_30125 = glam_release!(_active_30125, glam_args)
                    if __active_30125_in_alt_30157[]
                        __active_30125_in_alt_30157 = glam_release!(__active_30125_in_alt_30157, glam_args)
                    else
                        __active_30125_in_alt_30157 = glam_release!(__active_30125_in_alt_30157, glam_args)
                    end
                    break
                end
                _condition_30119 = glam_release!(_condition_30119, glam_args)
                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_30085_prev_30126 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_30136 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_30137 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_30085_prev_30126, _D_bucket_30085, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _init_arg_30136, _init_arg_30137, _start_30084, D, ) = kernel_f22653d6b6b44629911a51723e5c5f0b(D, _lo_30111, _hi_30112, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _start_30084, _D_bucket_30085, __D_bucket_30085_prev_30126, _init_arg_30136, _init_arg_30137, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                _hi_30112 = glam_release!(_hi_30112, glam_args)
                _lo_30111 = glam_release!(_lo_30111, glam_args)
                _active_30127 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30136[]) * Int(_init_arg_30137[]))), Int(_init_arg_30137[])), Int(_init_arg_30136[])))
                _init_arg_30136 = glam_release!(_init_arg_30136, glam_args)
                _init_arg_30137 = glam_release!(_init_arg_30137, glam_args)
                _D_reached_heavy_30116 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_30085, 0), finch_size(_G_H_30094, 1), ))
                _remaining_30109 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_30120 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_30132 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_30133 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_30085_prev_30126, _G_H_30094, _G_L_30091, _active_30127, _bucket_30108, _condition_30120, _delta_30083, _init_arg_30132, _init_arg_30133, _start_30084, D, ) = kernel_8210ad17ed5c4da9824f0652f7011736(_D_bucket_30085, _G_H_30094, D, _bucket_30108, _start_30084, _delta_30083, __D_bucket_30085_prev_30126, _G_L_30091, _active_30127, _D_reached_heavy_30116, _remaining_30109, _condition_30120, _init_arg_30132, _init_arg_30133, finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_H_30094, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_30116, 0), finch_size(_D_reached_heavy_30116, 1))
                _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                _D_reached_heavy_30116 = glam_release!(_D_reached_heavy_30116, glam_args)
                _remaining_30109 = glam_release!(_remaining_30109, glam_args)
                _active_30125 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30132[]) * Int(_init_arg_30133[]))), Int(_init_arg_30133[])), Int(_init_arg_30132[])))
                _init_arg_30132 = glam_release!(_init_arg_30132, glam_args)
                _init_arg_30133 = glam_release!(_init_arg_30133, glam_args)
                _init_arg_30168 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_30169 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_30085_prev_30126, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30120, _delta_30083, _init_arg_30168, _init_arg_30169, _start_30084, D, ) = kernel_00b81f57a7fa4deba210097a1941e3c1(_active_30127, __D_bucket_30085_prev_30126, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30120, _delta_30083, _start_30084, D, _init_arg_30168, _init_arg_30169)
                _active_30127 = glam_release!(_active_30127, glam_args)
                __active_30127_alt_30167 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30168[]) * Int(_init_arg_30169[]))), Int(_init_arg_30169[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30168[]) + 1)), zeros(Bool, Int(_init_arg_30168[]) * Int(_init_arg_30169[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30168[])))
                _init_arg_30168 = glam_release!(_init_arg_30168, glam_args)
                _init_arg_30169 = glam_release!(_init_arg_30169, glam_args)
                __active_30127_in_dense_30170 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30120, _delta_30083, _start_30084, D, ) = kernel_c36dc4c3dd784ed98d1605d1b7a0fb4f(__D_bucket_30085_prev_30126, __active_30127_alt_30167, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30120, _delta_30083, _start_30084, D, __active_30127_in_dense_30170)
                while _condition_30120[]
                    _condition_30120 = glam_release!(_condition_30120, glam_args)
                    _lo_30111 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_30112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_8015029175b14e93ac0f93140237c665(_start_30084, _bucket_30108, _delta_30083, D, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _lo_30111, _hi_30112, _D_bucket_30085, _count_30110, _condition_30119, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                    _count_30110 = glam_release!(_count_30110, glam_args)
                    while _condition_30119[]
                        _condition_30119 = glam_release!(_condition_30119, glam_args)
                        _D_bucket_prev_30086 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                        _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                        _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_30159 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_30160 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_30086, _D_bucket_30085 = _D_bucket_30085, _D_bucket_prev_30086
                        (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _init_arg_30159, _init_arg_30160, _lo_30111, _start_30084, D, ) = kernel_fc695f2085134852923207e6da7f4515(_D_bucket_30085, _G_L_30091, D, _lo_30111, _hi_30112, _active_30125, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _bucket_30108, _delta_30083, _start_30084, _D_bucket_prev_30086, _D_reached_30113, _count_30110, _condition_30119, _init_arg_30159, _init_arg_30160, finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_L_30091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1))
                        _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                        _count_30110 = glam_release!(_count_30110, glam_args)
                        __active_30125_alt_30158 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30159[]) * Int(_init_arg_30160[]))), Int(_init_arg_30160[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30159[]) + 1)), zeros(Bool, Int(_init_arg_30159[]) * Int(_init_arg_30160[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30159[])))
                        _init_arg_30159 = glam_release!(_init_arg_30159, glam_args)
                        _init_arg_30160 = glam_release!(_init_arg_30160, glam_args)
                        __active_30125_in_dense_30161 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_fde428b374844a538dedeef9c7d1abde(__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_dense_30161)
                        while _condition_30119[]
                            _condition_30119 = glam_release!(_condition_30119, glam_args)
                            _active_30125 = glam_release!(_active_30125, glam_args)
                            _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                            _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                            _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_8e585f51b72a4043800d00a184315858(_D_bucket_prev_30086, _D_bucket_30085, _G_L_30091, D, _lo_30111, _hi_30112, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _bucket_30108, _delta_30083, _start_30084, _active_30125, _D_reached_30113, _count_30110, _condition_30119, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_L_30091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_30125, 0), finch_size(_active_30125, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1))
                            _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                            _count_30110 = glam_release!(_count_30110, glam_args)
                            while _condition_30119[]
                                _condition_30119 = glam_release!(_condition_30119, glam_args)
                                if __active_30125_in_dense_30161[]
                                    __active_30125_in_dense_30161 = glam_release!(__active_30125_in_dense_30161, glam_args)
                                    _active_30125 = glam_release!(_active_30125, glam_args)
                                    _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                    __active_30125_nnz_30164 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_30125_use_dense_30162 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_30125_to_sparse_30163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_to_sparse_30163, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_be581b51447a4ff39f12a2a807ef3cab(_D_bucket_prev_30086, _D_bucket_30085, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, __active_30125_nnz_30164, __active_30125_use_dense_30162, __active_30125_to_sparse_30163, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_active_30125, 0), finch_size(_active_30125, 1))
                                    __active_30125_nnz_30164 = glam_release!(__active_30125_nnz_30164, glam_args)
                                    if __active_30125_to_sparse_30163[]
                                        __active_30125_to_sparse_30163 = glam_release!(__active_30125_to_sparse_30163, glam_args)
                                        __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                                        __active_30125_alt_30158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30125, 0), finch_size(_active_30125, 1), ))
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_131151ea2b7d4ca584f779c05e9fdfb0(_active_30125, __D_bucket_30085_prev_30126, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_alt_30158, finch_size(_active_30125, 0), finch_size(_active_30125, 1))
                                    else
                                        __active_30125_to_sparse_30163 = glam_release!(__active_30125_to_sparse_30163, glam_args)
                                    end
                                else
                                    __active_30125_in_dense_30161 = glam_release!(__active_30125_in_dense_30161, glam_args)
                                    __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                                    __active_30125_alt_30158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_dcaad63def2f4646930e4063507852df(_D_bucket_prev_30086, _D_bucket_30085, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_alt_30158, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1))
                                    __active_30125_stored_30165 = glam_dimension_size(__active_30125_alt_30158, 1)
                                    __active_30125_use_dense_30162 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_0e291bd9ade44f72be0398d0b8c2ccc0(__active_30125_stored_30165, __active_30125_alt_30158, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_use_dense_30162)
                                    __active_30125_stored_30165 = glam_release!(__active_30125_stored_30165, glam_args)
                                    if __active_30125_use_dense_30162[]
                                        _active_30125 = glam_release!(_active_30125, glam_args)
                                        _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1), ))
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_c572788c9dad440daf087d2da4fa2768(__active_30125_alt_30158, __D_bucket_30085_prev_30126, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1))
                                    end
                                end
                                __active_30125_in_dense_30161 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_e5b8dad60ce547e9a3fb58025744ed40(__active_30125_use_dense_30162, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_dense_30161)
                                if __active_30125_use_dense_30162[]
                                    __active_30125_use_dense_30162 = glam_release!(__active_30125_use_dense_30162, glam_args)
                                    _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30125, 0), finch_size(_G_L_30091, 1), ))
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_prev_30086, _D_reached_30113, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_03126adb884943a495b251d170801acc(_active_30125, _D_bucket_30085, _D_bucket_prev_30086, _G_L_30091, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_reached_30113, finch_size(_active_30125, 0), finch_size(_active_30125, 1), finch_size(_G_L_30091, 1))
                                    _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                                else
                                    __active_30125_use_dense_30162 = glam_release!(__active_30125_use_dense_30162, glam_args)
                                    _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_30125_alt_30158, 0), finch_size(_G_L_30091, 1), ))
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_prev_30086, _D_reached_30113, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_4f710b21d4b648f4844da859a5d825e4(__active_30125_alt_30158, _D_bucket_30085, _D_bucket_prev_30086, _G_L_30091, __D_bucket_30085_prev_30126, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_reached_30113, finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1), finch_size(_G_L_30091, 1))
                                    _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                                end
                                _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_fcb7bb512a9a4d18af5318cf9a26b4d4(D, _D_reached_30113, _lo_30111, _hi_30112, _D_bucket_prev_30086, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _start_30084, _D_bucket_30085, _count_30110, _condition_30119, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                                _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                                _count_30110 = glam_release!(_count_30110, glam_args)
                            end
                            _condition_30119 = glam_release!(_condition_30119, glam_args)
                            break
                        end
                        _condition_30119 = glam_release!(_condition_30119, glam_args)
                        __active_30125_in_alt_30166 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_alt_30166, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_645e50f89d28464faec11b6b07e3047d(__active_30125_in_dense_30161, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_alt_30166)
                        __active_30125_in_dense_30161 = glam_release!(__active_30125_in_dense_30161, glam_args)
                        _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                        _D_bucket_prev_30086 = glam_release!(_D_bucket_prev_30086, glam_args)
                        if __active_30125_in_alt_30166[]
                            __active_30125_in_alt_30166 = glam_release!(__active_30125_in_alt_30166, glam_args)
                            _active_30125 = glam_release!(_active_30125, glam_args)
                            _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1), ))
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_e73be45a33094ddfabfecf99e1d997be(__active_30125_alt_30158, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1))
                            __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                        else
                            __active_30125_in_alt_30166 = glam_release!(__active_30125_in_alt_30166, glam_args)
                            __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                        end
                        break
                    end
                    _condition_30119 = glam_release!(_condition_30119, glam_args)
                    _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                    _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_30127 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_30116 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_30109 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_30120 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30120, _delta_30083, _start_30084, D, ) = kernel_6bd2d9925aec4a32b8ad841a367fdfd6(D, _lo_30111, _hi_30112, __D_bucket_30085_prev_30126, _G_H_30094, _bucket_30108, _start_30084, _delta_30083, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_L_30091, _active_30125, _D_bucket_30085, _active_30127, _D_reached_heavy_30116, _remaining_30109, _condition_30120, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_30085_prev_30126, 0), finch_size(__D_bucket_30085_prev_30126, 1), finch_size(_G_H_30094, 1), finch_size(_active_30127, 0), finch_size(_active_30127, 1), finch_size(_D_reached_heavy_30116, 0), finch_size(_D_reached_heavy_30116, 1))
                    _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                    _D_reached_heavy_30116 = glam_release!(_D_reached_heavy_30116, glam_args)
                    _hi_30112 = glam_release!(_hi_30112, glam_args)
                    _lo_30111 = glam_release!(_lo_30111, glam_args)
                    _remaining_30109 = glam_release!(_remaining_30109, glam_args)
                    while _condition_30120[]
                        _condition_30120 = glam_release!(_condition_30120, glam_args)
                        _lo_30111 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_30112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_282fe172c53e41779d2b570786bf1441(_start_30084, _bucket_30108, _delta_30083, D, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _lo_30111, _hi_30112, _D_bucket_30085, _count_30110, _condition_30119, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                        _count_30110 = glam_release!(_count_30110, glam_args)
                        while _condition_30119[]
                            _condition_30119 = glam_release!(_condition_30119, glam_args)
                            _D_bucket_prev_30086 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                            _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), ))
                            _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_30159 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_30160 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_30086, _D_bucket_30085 = _D_bucket_30085, _D_bucket_prev_30086
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _init_arg_30159, _init_arg_30160, _lo_30111, _start_30084, D, ) = kernel_767c25de4d2346e4876b9b309c470cef(_D_bucket_30085, _G_L_30091, D, _lo_30111, _hi_30112, _active_30125, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _active_30127, _bucket_30108, _delta_30083, _start_30084, _D_bucket_prev_30086, _D_reached_30113, _count_30110, _condition_30119, _init_arg_30159, _init_arg_30160, finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_L_30091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1))
                            _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                            _count_30110 = glam_release!(_count_30110, glam_args)
                            __active_30125_alt_30158 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30159[]) * Int(_init_arg_30160[]))), Int(_init_arg_30160[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30159[]) + 1)), zeros(Bool, Int(_init_arg_30159[]) * Int(_init_arg_30160[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30159[])))
                            _init_arg_30159 = glam_release!(_init_arg_30159, glam_args)
                            _init_arg_30160 = glam_release!(_init_arg_30160, glam_args)
                            __active_30125_in_dense_30161 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_d69b6befe2df4f2e90694c52acc98975(__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_dense_30161)
                            while _condition_30119[]
                                _condition_30119 = glam_release!(_condition_30119, glam_args)
                                _active_30125 = glam_release!(_active_30125, glam_args)
                                _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_4fde20ffa10648628e93a8e448a4607b(_D_bucket_prev_30086, _D_bucket_30085, _G_L_30091, D, _lo_30111, _hi_30112, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _active_30127, _bucket_30108, _delta_30083, _start_30084, _active_30125, _D_reached_30113, _count_30110, _condition_30119, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1), finch_size(_G_L_30091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_30125, 0), finch_size(_active_30125, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1))
                                _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                                _count_30110 = glam_release!(_count_30110, glam_args)
                                while _condition_30119[]
                                    _condition_30119 = glam_release!(_condition_30119, glam_args)
                                    if __active_30125_in_dense_30161[]
                                        __active_30125_in_dense_30161 = glam_release!(__active_30125_in_dense_30161, glam_args)
                                        _active_30125 = glam_release!(_active_30125, glam_args)
                                        _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                        __active_30125_nnz_30164 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_30125_use_dense_30162 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_30125_to_sparse_30163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_to_sparse_30163, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_6583843cafaa444baf7be3f5941d6287(_D_bucket_prev_30086, _D_bucket_30085, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, __active_30125_nnz_30164, __active_30125_use_dense_30162, __active_30125_to_sparse_30163, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), finch_size(_active_30125, 0), finch_size(_active_30125, 1))
                                        __active_30125_nnz_30164 = glam_release!(__active_30125_nnz_30164, glam_args)
                                        if __active_30125_to_sparse_30163[]
                                            __active_30125_to_sparse_30163 = glam_release!(__active_30125_to_sparse_30163, glam_args)
                                            __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                                            __active_30125_alt_30158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30125, 0), finch_size(_active_30125, 1), ))
                                            (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_6c6ba0a1a0af4ea1ab61bcb3bc4e9058(_active_30125, __D_bucket_30085_prev_30126, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_alt_30158, finch_size(_active_30125, 0), finch_size(_active_30125, 1))
                                        else
                                            __active_30125_to_sparse_30163 = glam_release!(__active_30125_to_sparse_30163, glam_args)
                                        end
                                    else
                                        __active_30125_in_dense_30161 = glam_release!(__active_30125_in_dense_30161, glam_args)
                                        __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                                        __active_30125_alt_30158 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1), ))
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_e1c6214883d24d2f853da7a6a38a0b82(_D_bucket_prev_30086, _D_bucket_30085, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_alt_30158, finch_size(_D_bucket_prev_30086, 0), finch_size(_D_bucket_prev_30086, 1))
                                        __active_30125_stored_30165 = glam_dimension_size(__active_30125_alt_30158, 1)
                                        __active_30125_use_dense_30162 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_28ab2bbdd2214343903c2ace3b958dc1(__active_30125_stored_30165, __active_30125_alt_30158, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_use_dense_30162)
                                        __active_30125_stored_30165 = glam_release!(__active_30125_stored_30165, glam_args)
                                        if __active_30125_use_dense_30162[]
                                            _active_30125 = glam_release!(_active_30125, glam_args)
                                            _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1), ))
                                            (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_f4f1f83b9a254d16a4badf26bda3e2a6(__active_30125_alt_30158, __D_bucket_30085_prev_30126, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1))
                                        end
                                    end
                                    __active_30125_in_dense_30161 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30125_use_dense_30162, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_77adeb61e3e54b37995371a024342bc9(__active_30125_use_dense_30162, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_dense_30161)
                                    if __active_30125_use_dense_30162[]
                                        __active_30125_use_dense_30162 = glam_release!(__active_30125_use_dense_30162, glam_args)
                                        _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30125, 0), finch_size(_G_L_30091, 1), ))
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_prev_30086, _D_reached_30113, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_c5c5f98db92f40fdbcacfd11cbf3462c(_active_30125, _D_bucket_30085, _D_bucket_prev_30086, _G_L_30091, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_reached_30113, finch_size(_active_30125, 0), finch_size(_active_30125, 1), finch_size(_G_L_30091, 1))
                                        _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                                    else
                                        __active_30125_use_dense_30162 = glam_release!(__active_30125_use_dense_30162, glam_args)
                                        _D_reached_30113 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_30125_alt_30158, 0), finch_size(_G_L_30091, 1), ))
                                        (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_prev_30086, _D_reached_30113, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_b3982f2ed509416db878106970ba0904(__active_30125_alt_30158, _D_bucket_30085, _D_bucket_prev_30086, _G_L_30091, __D_bucket_30085_prev_30126, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _D_reached_30113, finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1), finch_size(_G_L_30091, 1))
                                        _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                                    end
                                    _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_30110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_30119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _D_bucket_prev_30086, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30119, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_2276050724bb483e965b85d66c5f46ac(D, _D_reached_30113, _lo_30111, _hi_30112, _D_bucket_prev_30086, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_dense_30161, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, _D_bucket_30085, _count_30110, _condition_30119, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_30113, 0), finch_size(_D_reached_30113, 1), finch_size(_D_bucket_30085, 0), finch_size(_D_bucket_30085, 1))
                                    _D_reached_30113 = glam_release!(_D_reached_30113, glam_args)
                                    _count_30110 = glam_release!(_count_30110, glam_args)
                                end
                                _condition_30119 = glam_release!(_condition_30119, glam_args)
                                break
                            end
                            _condition_30119 = glam_release!(_condition_30119, glam_args)
                            __active_30125_in_alt_30166 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30125_in_alt_30166, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_90b60121e3f54c2cb8c93f9da88cc80d(__active_30125_in_dense_30161, __D_bucket_30085_prev_30126, __active_30125_alt_30158, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, __active_30125_in_alt_30166)
                            __active_30125_in_dense_30161 = glam_release!(__active_30125_in_dense_30161, glam_args)
                            _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                            _D_bucket_prev_30086 = glam_release!(_D_bucket_prev_30086, glam_args)
                            if __active_30125_in_alt_30166[]
                                __active_30125_in_alt_30166 = glam_release!(__active_30125_in_alt_30166, glam_args)
                                _active_30125 = glam_release!(_active_30125, glam_args)
                                _active_30125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1), ))
                                (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, ) = kernel_2fab6ce55e034628a5c5e07c1f96900f(__active_30125_alt_30158, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30127, _bucket_30108, _delta_30083, _hi_30112, _lo_30111, _start_30084, D, _active_30125, finch_size(__active_30125_alt_30158, 0), finch_size(__active_30125_alt_30158, 1))
                                __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                            else
                                __active_30125_in_alt_30166 = glam_release!(__active_30125_in_alt_30166, glam_args)
                                __active_30125_alt_30158 = glam_release!(__active_30125_alt_30158, glam_args)
                            end
                            break
                        end
                        _condition_30119 = glam_release!(_condition_30119, glam_args)
                        _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                        _D_bucket_30085 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_2347a1cb420e41aab4fea2d74181ecae(D, _lo_30111, _hi_30112, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, _D_bucket_30085, finch_size(D, 0), finch_size(D, 1))
                        _hi_30112 = glam_release!(_hi_30112, glam_args)
                        _lo_30111 = glam_release!(_lo_30111, glam_args)
                        if __active_30127_in_dense_30170[]
                            __active_30127_in_dense_30170 = glam_release!(__active_30127_in_dense_30170, glam_args)
                            _active_30127 = glam_release!(_active_30127, glam_args)
                            _active_30127 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_30085_prev_30126, 0), finch_size(__D_bucket_30085_prev_30126, 1), ))
                            __active_30127_nnz_30173 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_30127_use_dense_30171 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_30127_to_sparse_30172 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_to_sparse_30172, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_743fcf2ed8384b93877d8801a74313f7(__D_bucket_30085_prev_30126, _D_bucket_30085, __active_30127_alt_30167, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _start_30084, D, _active_30127, __active_30127_nnz_30173, __active_30127_use_dense_30171, __active_30127_to_sparse_30172, finch_size(__D_bucket_30085_prev_30126, 0), finch_size(__D_bucket_30085_prev_30126, 1), finch_size(_active_30127, 0), finch_size(_active_30127, 1))
                            __active_30127_nnz_30173 = glam_release!(__active_30127_nnz_30173, glam_args)
                            if __active_30127_to_sparse_30172[]
                                __active_30127_to_sparse_30172 = glam_release!(__active_30127_to_sparse_30172, glam_args)
                                __active_30127_alt_30167 = glam_release!(__active_30127_alt_30167, glam_args)
                                __active_30127_alt_30167 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30127, 0), finch_size(_active_30127, 1), ))
                                (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_097183169ebf41f6ab4aed0a37a5bcef(_active_30127, __D_bucket_30085_prev_30126, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _start_30084, D, __active_30127_alt_30167, finch_size(_active_30127, 0), finch_size(_active_30127, 1))
                            else
                                __active_30127_to_sparse_30172 = glam_release!(__active_30127_to_sparse_30172, glam_args)
                            end
                        else
                            __active_30127_in_dense_30170 = glam_release!(__active_30127_in_dense_30170, glam_args)
                            __active_30127_alt_30167 = glam_release!(__active_30127_alt_30167, glam_args)
                            __active_30127_alt_30167 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_30085_prev_30126, 0), finch_size(__D_bucket_30085_prev_30126, 1), ))
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_065ae6ef5aa0451a80f4398041d1e9e8(__D_bucket_30085_prev_30126, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, __active_30127_alt_30167, finch_size(__D_bucket_30085_prev_30126, 0), finch_size(__D_bucket_30085_prev_30126, 1))
                            __active_30127_stored_30174 = glam_dimension_size(__active_30127_alt_30167, 1)
                            __active_30127_use_dense_30171 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_a5036468e8e94393bdffce72cdd12912(__active_30127_stored_30174, __active_30127_alt_30167, __D_bucket_30085_prev_30126, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, __active_30127_use_dense_30171)
                            __active_30127_stored_30174 = glam_release!(__active_30127_stored_30174, glam_args)
                            if __active_30127_use_dense_30171[]
                                _active_30127 = glam_release!(_active_30127, glam_args)
                                _active_30127 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30127_alt_30167, 0), finch_size(__active_30127_alt_30167, 1), ))
                                (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_2f07362549924abbb5a28378870b97d5(__active_30127_alt_30167, __D_bucket_30085_prev_30126, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _start_30084, D, _active_30127, finch_size(__active_30127_alt_30167, 0), finch_size(__active_30127_alt_30167, 1))
                            end
                        end
                        __active_30127_in_dense_30170 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, __active_30127_use_dense_30171, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_2e641353fef1465ca7fb91e674f2d3dd(__active_30127_use_dense_30171, __D_bucket_30085_prev_30126, __active_30127_alt_30167, _D_bucket_30085, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, __active_30127_in_dense_30170)
                        if __active_30127_use_dense_30171[]
                            __active_30127_use_dense_30171 = glam_release!(__active_30127_use_dense_30171, glam_args)
                            _D_reached_heavy_30116 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30127, 0), finch_size(_G_H_30094, 1), ))
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_reached_heavy_30116, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_4c84306679e743eb8b97cbd24487942f(_active_30127, _D_bucket_30085, __D_bucket_30085_prev_30126, _G_H_30094, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_L_30091, _active_30125, _bucket_30108, _delta_30083, _start_30084, D, _D_reached_heavy_30116, finch_size(_active_30127, 0), finch_size(_active_30127, 1), finch_size(_G_H_30094, 1))
                            _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                        else
                            __active_30127_use_dense_30171 = glam_release!(__active_30127_use_dense_30171, glam_args)
                            _D_reached_heavy_30116 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_30127_alt_30167, 0), finch_size(_G_H_30094, 1), ))
                            (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _D_reached_heavy_30116, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, ) = kernel_31bcbf66cf004aa5bbe134bcf27dc80d(__active_30127_alt_30167, _D_bucket_30085, __D_bucket_30085_prev_30126, _G_H_30094, __active_30127_in_dense_30170, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _delta_30083, _start_30084, D, _D_reached_heavy_30116, finch_size(__active_30127_alt_30167, 0), finch_size(__active_30127_alt_30167, 1), finch_size(_G_H_30094, 1))
                            _D_bucket_30085 = glam_release!(_D_bucket_30085, glam_args)
                        end
                        _remaining_30109 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_30120 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _bucket_30108, _condition_30120, _delta_30083, _start_30084, D, ) = kernel_d7c576e639be491d92241066d9f25f5a(D, _D_reached_heavy_30116, _bucket_30108, _start_30084, _delta_30083, __D_bucket_30085_prev_30126, __active_30127_alt_30167, __active_30127_in_dense_30170, _G_H_30094, _G_L_30091, _active_30125, _active_30127, _remaining_30109, _condition_30120, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_30116, 0), finch_size(_D_reached_heavy_30116, 1))
                        _D_reached_heavy_30116 = glam_release!(_D_reached_heavy_30116, glam_args)
                        _remaining_30109 = glam_release!(_remaining_30109, glam_args)
                    end
                    _condition_30120 = glam_release!(_condition_30120, glam_args)
                    break
                end
                _condition_30120 = glam_release!(_condition_30120, glam_args)
                __active_30127_in_alt_30175 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_30127_in_alt_30175, D, ) = kernel_80a33f77497f4905aa0084438f459442(__active_30127_in_dense_30170, D, __active_30127_in_alt_30175)
                __D_bucket_30085_prev_30126 = glam_release!(__D_bucket_30085_prev_30126, glam_args)
                __active_30127_alt_30167 = glam_release!(__active_30127_alt_30167, glam_args)
                __active_30127_in_dense_30170 = glam_release!(__active_30127_in_dense_30170, glam_args)
                _G_H_30094 = glam_release!(_G_H_30094, glam_args)
                _G_L_30091 = glam_release!(_G_L_30091, glam_args)
                _active_30125 = glam_release!(_active_30125, glam_args)
                _active_30127 = glam_release!(_active_30127, glam_args)
                _bucket_30108 = glam_release!(_bucket_30108, glam_args)
                _delta_30083 = glam_release!(_delta_30083, glam_args)
                _start_30084 = glam_release!(_start_30084, glam_args)
                if __active_30127_in_alt_30175[]
                    __active_30127_in_alt_30175 = glam_release!(__active_30127_in_alt_30175, glam_args)
                else
                    __active_30127_in_alt_30175 = glam_release!(__active_30127_in_alt_30175, glam_args)
                end
                break
            end
            _condition_30120 = glam_release!(_condition_30120, glam_args)
            _G_H_30094 = glam_release!(_G_H_30094, glam_args)
            _G_L_30091 = glam_release!(_G_L_30091, glam_args)
            _bucket_30108 = glam_release!(_bucket_30108, glam_args)
            _delta_30083 = glam_release!(_delta_30083, glam_args)
            _start_30084 = glam_release!(_start_30084, glam_args)
        end
    else
        _condition_30123 = glam_release!(_condition_30123, glam_args)
        _changed_30239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _changed_30239, D, G, ) = kernel_bd40bba881814dd2bc1a79c64523e462(__active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, D, G, _changed_30239)
        while _changed_30239[]
            _changed_30239 = glam_release!(_changed_30239, glam_args)
            _D_prev_30128 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_30138 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_30139 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (__active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, _init_arg_30138, _init_arg_30139, D, G, ) = kernel_2cabfbbe1a1b4b8eb00e551c0fce8ab6(D, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, G, _D_prev_30128, _init_arg_30138, _init_arg_30139, finch_size(D, 0), finch_size(D, 1))
            _active_30129 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30138[]) * Int(_init_arg_30139[]))), Int(_init_arg_30139[])), Int(_init_arg_30138[])))
            _init_arg_30138 = glam_release!(_init_arg_30138, glam_args)
            _init_arg_30139 = glam_release!(_init_arg_30139, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_30177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_30178 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (__active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, _init_arg_30177, _init_arg_30178, D, G, ) = kernel_0ab2a616fa4b42f59c16f351627b3b28(D, G, _active_30129, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, D_new, _init_arg_30177, _init_arg_30178, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_30129 = glam_release!(_active_30129, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_30129_alt_30176 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30177[]) * Int(_init_arg_30178[]))), Int(_init_arg_30178[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30177[]) + 1)), zeros(Bool, Int(_init_arg_30177[]) * Int(_init_arg_30178[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30177[])))
            _init_arg_30177 = glam_release!(_init_arg_30177, glam_args)
            _init_arg_30178 = glam_release!(_init_arg_30178, glam_args)
            __active_30129_in_dense_30179 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_30216 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, _changed_30216, D, G, ) = kernel_9fb0cb0eb03e414891bcd99181383a27(__active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, D, G, __active_30129_in_dense_30179, _changed_30216)
            while _changed_30216[]
                _changed_30216 = glam_release!(_changed_30216, glam_args)
                _active_30129 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), ))
                _changed_30185 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, _active_30129, _changed_30185, D, D_new, G, ) = kernel_d5777213e5b44d1cb58c3ef17979e4a1(_D_prev_30128, D, G, __active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _active_30129, D_new, _changed_30185, finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), finch_size(G, 1), finch_size(_active_30129, 0), finch_size(_active_30129, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                while _changed_30185[]
                    _changed_30185 = glam_release!(_changed_30185, glam_args)
                    ___active_30129_alt_30176_prev_30186 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_30129_alt_30176, 0), finch_size(__active_30129_alt_30176, 1), ))
                    ___active_30129_in_dense_30179_prev_30190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_nnz_30182_prev_30192 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_30129_stored_30183_prev_30194 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    ___active_30129_to_sparse_30181_prev_30196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_use_dense_30180_prev_30198 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_30128_prev_30200 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), ))
                    __active_30129_prev_30204 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_30129, 0), finch_size(_active_30129, 1), ))
                    _D_prev_30208 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_new_prev_30212 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                    (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_d31a89f822c943bbada78b992a6d7701(__active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, _active_30129, D, D_new, G, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_prev_30204, _D_prev_30208, _D_new_prev_30212, finch_size(__active_30129_alt_30176, 0), finch_size(__active_30129_alt_30176, 1), finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), finch_size(_active_30129, 0), finch_size(_active_30129, 1), finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                    D_new = glam_release!(D_new, glam_args)
                    if __active_30129_in_dense_30179[]
                        __active_30129_in_dense_30179 = glam_release!(__active_30129_in_dense_30179, glam_args)
                        _active_30129 = glam_release!(_active_30129, glam_args)
                        _active_30129 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), ))
                        __active_30129_nnz_30182 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_30129_use_dense_30180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_30129_to_sparse_30181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_6e90f63c741e40499ee2e41904da672c(_D_prev_30128, D, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_prev_30204, __active_30129_stored_30183, _D_new_prev_30212, _D_prev_30208, G, _active_30129, __active_30129_nnz_30182, __active_30129_use_dense_30180, __active_30129_to_sparse_30181, finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), finch_size(_active_30129, 0), finch_size(_active_30129, 1))
                        if __active_30129_to_sparse_30181[]
                            __active_30129_alt_30176 = glam_release!(__active_30129_alt_30176, glam_args)
                            __active_30129_alt_30176 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_30129, 0), finch_size(_active_30129, 1), ))
                            (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_8cbaf646f1924db3ac9cf03ef2d0d414(_active_30129, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, D, G, __active_30129_alt_30176, finch_size(_active_30129, 0), finch_size(_active_30129, 1))
                        end
                    else
                        __active_30129_in_dense_30179 = glam_release!(__active_30129_in_dense_30179, glam_args)
                        __active_30129_alt_30176 = glam_release!(__active_30129_alt_30176, glam_args)
                        __active_30129_alt_30176 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), ))
                        (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_to_sparse_30181, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_9dcf66ab205f43d9b45f001f6cda3b26(_D_prev_30128, D, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_to_sparse_30181, _D_new_prev_30212, _D_prev_30208, _active_30129, G, __active_30129_alt_30176, finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1))
                        __active_30129_stored_30183 = glam_dimension_size(__active_30129_alt_30176, 1)
                        __active_30129_use_dense_30180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_509b11fe5c034c15a2d17133f0563d03(__active_30129_stored_30183, __active_30129_alt_30176, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_to_sparse_30181, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, __active_30129_use_dense_30180)
                        if __active_30129_use_dense_30180[]
                            _active_30129 = glam_release!(_active_30129, glam_args)
                            _active_30129 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30129_alt_30176, 0), finch_size(__active_30129_alt_30176, 1), ))
                            (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_07bfa3004aff4d8a9317e04bfa5edc1c(__active_30129_alt_30176, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, D, G, _active_30129, finch_size(__active_30129_alt_30176, 0), finch_size(__active_30129_alt_30176, 1))
                        end
                    end
                    __active_30129_in_dense_30179 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, ) = kernel_e6bec51a27824f01a6735cd89e64c8c6(__active_30129_use_dense_30180, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, G, __active_30129_in_dense_30179)
                    if __active_30129_use_dense_30180[]
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_30129, 0), finch_size(G, 1), ))
                        (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, D_new, G, ) = kernel_30e448eb2fa74d3fbfdbd6b60e2d2beb(_active_30129, D, _D_prev_30128, G, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30208, D_new, finch_size(_active_30129, 0), finch_size(_active_30129, 1), finch_size(G, 1))
                    else
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30129_alt_30176, 0), finch_size(G, 1), ))
                        (___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30128, _D_prev_30208, _active_30129, D, D_new, G, ) = kernel_55924521dc58464eb208d242a7e28805(__active_30129_alt_30176, D, _D_prev_30128, G, ___active_30129_alt_30176_prev_30186, ___active_30129_in_dense_30179_prev_30190, ___active_30129_nnz_30182_prev_30192, ___active_30129_stored_30183_prev_30194, ___active_30129_to_sparse_30181_prev_30196, ___active_30129_use_dense_30180_prev_30198, __D_prev_30128_prev_30200, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_prev_30204, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_new_prev_30212, _D_prev_30208, _active_30129, D_new, finch_size(__active_30129_alt_30176, 0), finch_size(__active_30129_alt_30176, 1), finch_size(G, 1))
                    end
                    ___active_30129_alt_30176_changed_30189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_in_dense_30179_changed_30191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_nnz_30182_changed_30193 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_stored_30183_changed_30195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_to_sparse_30181_changed_30197 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_30129_use_dense_30180_changed_30199 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_30128_changed_30203 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_30129_changed_30207 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_30211 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_new_changed_30215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_30185 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_30129_alt_30176, __active_30129_in_dense_30179, __active_30129_nnz_30182, __active_30129_stored_30183, __active_30129_to_sparse_30181, __active_30129_use_dense_30180, _D_prev_30128, _active_30129, _changed_30185, D, D_new, G, ) = kernel_b41b4ff147e248c984e9bb53d6025713(D, D_new, __active_30129_alt_30176, ___active_30129_alt_30176_prev_30186, __active_30129_in_dense_30179, ___active_30129_in_dense_30179_prev_30190, __active_30129_nnz_30182, ___active_30129_nnz_30182_prev_30192, __active_30129_stored_30183, ___active_30129_stored_30183_prev_30194, __active_30129_to_sparse_30181, ___active_30129_to_sparse_30181_prev_30196, __active_30129_use_dense_30180, ___active_30129_use_dense_30180_prev_30198, _D_prev_30128, __D_prev_30128_prev_30200, _active_30129, __active_30129_prev_30204, _D_prev_30208, _D_new_prev_30212, G, ___active_30129_alt_30176_changed_30189, ___active_30129_in_dense_30179_changed_30191, ___active_30129_nnz_30182_changed_30193, ___active_30129_stored_30183_changed_30195, ___active_30129_to_sparse_30181_changed_30197, ___active_30129_use_dense_30180_changed_30199, __D_prev_30128_changed_30203, __active_30129_changed_30207, _D_changed_30211, _D_new_changed_30215, _changed_30185, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(__active_30129_alt_30176, 0), finch_size(__active_30129_alt_30176, 1), finch_size(_D_prev_30128, 0), finch_size(_D_prev_30128, 1), finch_size(_active_30129, 0), finch_size(_active_30129, 1))
                    ___active_30129_alt_30176_changed_30189 = glam_release!(___active_30129_alt_30176_changed_30189, glam_args)
                    ___active_30129_alt_30176_prev_30186 = glam_release!(___active_30129_alt_30176_prev_30186, glam_args)
                    ___active_30129_in_dense_30179_changed_30191 = glam_release!(___active_30129_in_dense_30179_changed_30191, glam_args)
                    ___active_30129_in_dense_30179_prev_30190 = glam_release!(___active_30129_in_dense_30179_prev_30190, glam_args)
                    ___active_30129_nnz_30182_changed_30193 = glam_release!(___active_30129_nnz_30182_changed_30193, glam_args)
                    ___active_30129_nnz_30182_prev_30192 = glam_release!(___active_30129_nnz_30182_prev_30192, glam_args)
                    ___active_30129_stored_30183_changed_30195 = glam_release!(___active_30129_stored_30183_changed_30195, glam_args)
                    ___active_30129_stored_30183_prev_30194 = glam_release!(___active_30129_stored_30183_prev_30194, glam_args)
                    ___active_30129_to_sparse_30181_changed_30197 = glam_release!(___active_30129_to_sparse_30181_changed_30197, glam_args)
                    ___active_30129_to_sparse_30181_prev_30196 = glam_release!(___active_30129_to_sparse_30181_prev_30196, glam_args)
                    ___active_30129_use_dense_30180_changed_30199 = glam_release!(___active_30129_use_dense_30180_changed_30199, glam_args)
                    ___active_30129_use_dense_30180_prev_30198 = glam_release!(___active_30129_use_dense_30180_prev_30198, glam_args)
                    __D_prev_30128_changed_30203 = glam_release!(__D_prev_30128_changed_30203, glam_args)
                    __D_prev_30128_prev_30200 = glam_release!(__D_prev_30128_prev_30200, glam_args)
                    __active_30129_changed_30207 = glam_release!(__active_30129_changed_30207, glam_args)
                    __active_30129_prev_30204 = glam_release!(__active_30129_prev_30204, glam_args)
                    _D_changed_30211 = glam_release!(_D_changed_30211, glam_args)
                    _D_new_changed_30215 = glam_release!(_D_new_changed_30215, glam_args)
                    _D_new_prev_30212 = glam_release!(_D_new_prev_30212, glam_args)
                    _D_prev_30208 = glam_release!(_D_prev_30208, glam_args)
                end
                _changed_30185 = glam_release!(_changed_30185, glam_args)
                break
            end
            _changed_30216 = glam_release!(_changed_30216, glam_args)
            __active_30129_in_alt_30184 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_30129_in_alt_30184, D, ) = kernel_80a33f77497f4905aa0084438f459442(__active_30129_in_dense_30179, D, __active_30129_in_alt_30184)
            __active_30129_alt_30176 = glam_release!(__active_30129_alt_30176, glam_args)
            __active_30129_in_dense_30179 = glam_release!(__active_30129_in_dense_30179, glam_args)
            _D_prev_30128 = glam_release!(_D_prev_30128, glam_args)
            _active_30129 = glam_release!(_active_30129, glam_args)
            D_new = glam_release!(D_new, glam_args)
            if __active_30129_in_alt_30184[]
                __active_30129_in_alt_30184 = glam_release!(__active_30129_in_alt_30184, glam_args)
            else
                __active_30129_in_alt_30184 = glam_release!(__active_30129_in_alt_30184, glam_args)
            end
            break
        end
        _changed_30239 = glam_release!(_changed_30239, glam_args)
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
