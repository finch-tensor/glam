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

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The number of entries row i of the matrix A stores, for each row i, as a
# Dense Float64 vector with fill 0.0. A is Dense over its rows (Python axis
# 0), and its rows are the inner level. A sparse row level reads only its ptr
# vector, so this never walks the edges. It counts the stored entries, so it
# equals the sum of A over each row only when A stores no explicit fills.
function glam_outdegree(A)
    rows = A.lvl
    n = rows.shape
    deg = Vector{Float64}(undef, n)
    glam_row_lengths!(deg, rows.lvl)
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, deg), n))
end

glam_row_lengths!(deg, lvl::Finch.DenseLevel) = fill!(deg, lvl.shape)

function glam_row_lengths!(
    deg, lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel},
)
    ptr = lvl.ptr
    @inbounds for i in eachindex(deg)
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return deg
end

# block kernel 0
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16310 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16311 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16311, D, G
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
    Finch.@finch_kernel function kernel_db0d57b960184f9db5016160b8412715(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#16275 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16276 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#16271, #init_arg#16275, #init_arg#16276, #start#16272, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_d5089eab310849ebace765deac59d110(v0,v1,v2,v3,v4,v5,v6,v7)
        v2[] := 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4[] := finch_size(v0,0)
        v5[] := finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16285 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16273, #condition#16309, #delta#16271, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_4827953309ef4a0c8aea94d477918b81(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16287 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16295 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16318 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16319 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16286, #condition#16295, #delta#16271, #init_arg#16318, #init_arg#16319, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_1da8c1f4d55d4155858f93601944f60e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v5,v7,v1,v8,v9,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16288 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16273, #active#16312, #bucket#16286, #condition#16294, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_db731759037c4c0eb9f9ff3bc2e5b01e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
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
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16291 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16288 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16294 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16329 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16330 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #condition#16294, #delta#16271, #hi#16290, #init_arg#16329, #init_arg#16330, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_62ddf6902bfd4cf2a06a8354c9e4a605(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v20,v23,v24,v25,v26)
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
        v13[] := finch_size(v5,0)
        v14[] := finch_size(v5,1)
        return v0,v9,v5,v6,v12,v7,v4,v13,v14,v3,v8,v2,v1
    end
end)

# block kernel 6
# arguments: ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16294 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_in_dense#16331, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #condition#16294, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_7abddd87f7ba4466a989f9f4ad603323(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16291 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16288 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_in_dense#16331, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #condition#16294, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_e7ece3c64d8240b68b1c7db9f32bfcf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v22,v25,v26,v27,v28)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_nnz#16334 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16312_use_dense#16332 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16312_to_sparse#16333 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_to_sparse#16333, ##active#16312_use_dense#16332, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_e05b89cd66054bd58614aea499cf9c17(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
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
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_use_dense#16332 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16312_alt#16328, ##active#16312_use_dense#16332, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_7efb5d3499c4445f886646b57c22c4dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16312_alt#16328, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_0dc749583ce04c138e7589008346fd4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#16312_stored#16335 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_use_dense#16332 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_use_dense#16332, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_40546ab837834875bff80fefeb884966(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_use_dense#16332 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16312_alt#16328, ##active#16312_use_dense#16332, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_1c593f5547954ef7a6e50174f7c927cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##active#16312_use_dense#16332 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_in_dense#16331, ##active#16312_use_dense#16332, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_9f8bf989d6fb4c629df1db52f265bab6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16291 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16312_alt#16328, ##active#16312_in_dense#16331, #D_bucket_prev#16274, #D_reached#16291, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_bdafdcf385f34cbb8db84c65c6982f4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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
# arguments: ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16291 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16312_alt#16328, ##active#16312_in_dense#16331, #D_bucket_prev#16274, #D_reached#16291, #active#16312, #bucket#16286, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_b5f2ba9c572241bfb7454b8a207c7c17(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16291 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16288 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_in_dense#16331, #D_bucket#16273, #D_bucket_prev#16274, #active#16312, #bucket#16286, #condition#16294, #delta#16271, #hi#16290, #lo#16289, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_2dd3b1e1ab8046bf9104f2d3ca079b53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27,v28)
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
# arguments: ##active#16312_in_dense#16331 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16312_in_alt#16336 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16312_alt#16328, ##active#16312_in_alt#16336, #active#16312, #bucket#16286, #delta#16271, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_3150441d65d44f2587505281387b1099(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 18
# arguments: ##active#16312_alt#16328 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #active#16312, #bucket#16286, #delta#16271, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_97ffec2afdbc4b02962d365281a50e90(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #bucket#16286 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16287 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#16312, #bucket#16286, #condition#16295, #delta#16271, #start#16272, D, G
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
    Finch.@finch_kernel function kernel_b734a4e7a7fd4eda9c9f88275154cda9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16297 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16308 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16282, #G_L#16279, #bucket#16296, #condition#16308, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_a6029ade5fe7412c95289f710302743b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 21
# arguments: #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16273, #G_H#16282, #G_L#16279, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_aa742df86685417a8b49d82c2b7d193d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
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
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16322 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16323 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #bucket#16296, #delta#16271, #hi#16300, #init_arg#16322, #init_arg#16323, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_ec4a896036e447928a051e8355a4b771(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v9[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v0,v9,v1,v2,v3,v4,v5,v10,v11,v6,v7,v8
    end
end)

# block kernel 23
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16338 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16339 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #init_arg#16338, #init_arg#16339, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_f3f12388e4d647499df9763a7a47e2ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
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
        v14[] := finch_size(v6,0)
        v15[] := finch_size(v6,1)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v15,v3,v10,v2
    end
end)

# block kernel 24
# arguments: ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_alt#16337, ##active#16313_in_dense#16340, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_87d73249c20d48e0ad5a46d674bf9515(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_alt#16337, ##active#16313_in_dense#16340, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_3a0afb31f45a4e26af4d239d9b52e0a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_nnz#16343 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16313_use_dense#16341 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16313_to_sparse#16342 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_alt#16337, ##active#16313_to_sparse#16342, ##active#16313_use_dense#16341, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_eb926525c972404899d3690acbd9c4a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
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
        v13[] := (v12[] > (0.1 * (finch_size(v11,0) * finch_size(v11,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16341 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16313_alt#16337, ##active#16313_use_dense#16341, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_c7fc81d0072f4fd3b51f76a79e93a5e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16313_alt#16337, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_c138044375af4252ae5814ffeb7558b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##active#16313_stored#16344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16341 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_alt#16337, ##active#16313_use_dense#16341, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_ac293af689644cb186ec9326c8a807a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16341 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16313_alt#16337, ##active#16313_use_dense#16341, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_9323b08aac4e4f899621a8f9d9b46d44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: ##active#16313_use_dense#16341 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_alt#16337, ##active#16313_in_dense#16340, ##active#16313_use_dense#16341, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_ca6e46c85c8744868a09e40f02c3ca02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16313_alt#16337, ##active#16313_in_dense#16340, #D_bucket_prev#16274, #D_reached#16301, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_e6626fe5fdcc4d05af634d4b04a7a3b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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
# arguments: ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16313_alt#16337, ##active#16313_in_dense#16340, #D_bucket_prev#16274, #D_reached#16301, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_f2f38742ba2e453c856215bda2c9541e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16337 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_alt#16337, ##active#16313_in_dense#16340, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_d082b8bbf75d420d99c3dbdafbab91f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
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
# arguments: ##active#16313_in_dense#16340 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_alt#16345 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16313_in_alt#16345, #G_H#16282, #G_L#16279, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_82ca6f378280493ca76f0754a74d1a32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16324 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16325 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16273_prev#16314, #D_bucket#16273, #G_H#16282, #G_L#16279, #bucket#16296, #delta#16271, #init_arg#16324, #init_arg#16325, #start#16272, D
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
    Finch.@finch_kernel function kernel_6f54473e13c74384955822c05fa5b77c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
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
        v10[] := finch_size(v8,0)
        v11[] := finch_size(v8,1)
        return v9,v8,v3,v4,v5,v6,v10,v11,v7,v0
    end
end)

# block kernel 37
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#16297 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16308 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16320 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16321 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16273_prev#16314, #G_H#16282, #G_L#16279, #active#16315, #bucket#16296, #condition#16308, #delta#16271, #init_arg#16320, #init_arg#16321, #start#16272, D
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
    Finch.@finch_kernel function kernel_25faf316724d487687977d4de9ff16ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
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
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v6,v1,v7,v8,v3,v11,v5,v12,v13,v4,v2
    end
end)

# block kernel 38
# arguments: #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16308 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16356 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16357 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16273_prev#16314, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16308, #delta#16271, #init_arg#16356, #init_arg#16357, #start#16272, D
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
    Finch.@finch_kernel function kernel_89a4d8d8fb914af2a9821291ec5b9b5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 39
# arguments: ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16308 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16308, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_55bd491662dd4bb5b85e56fc3a0f9b11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 40
# arguments: #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_59eb62ebfd1949b4b7e2cc709c3406cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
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
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16347 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16348 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #init_arg#16347, #init_arg#16348, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_5221a718e313459483966cd7c507dfd3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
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
        v17[] := finch_size(v5,0)
        v18[] := finch_size(v5,1)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v18,v3,v12,v2
    end
end)

# block kernel 42
# arguments: ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_28bfec733698401f84af55a1e56a2a24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_15e7e40afc624361ac687951117b8532(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_nnz#16352 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16313_to_sparse#16351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_to_sparse#16351, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_74bf9e1847354df89724f66866e0f82d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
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
        v16[] := (v15[] > (0.1 * (finch_size(v14,0) * finch_size(v14,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 45
# arguments: #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_d2aa1eedcfc44c54ac0c9bc05e90beae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_64ab5307cee0472ca0152ae3657149d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#16313_stored#16353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_6ee6e99b33be4cba9e34b32251cb4d32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_4b4590452097434eb1a9451138276cc3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_f1375187f22748228c936b1051c26234(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket_prev#16274, #D_reached#16301, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_31cc361f3b234b98ad1d58885eb67a0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
# arguments: ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket_prev#16274, #D_reached#16301, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_e21bc856f7e2477ba2f0128ce82f6ced(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_d8c5e060417f410aab0b0ef8afe505d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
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
# arguments: ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_alt#16354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_alt#16354, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_b3d4571357f9495fb7d1f521aac84fae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_a3dd9fa7964f4fcdb42d15fe211b13ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#16297 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16308 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16308, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_3c7ec47ba95745e9a85a5ed7ff2c9f5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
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
# arguments: #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_456cb40db4a44a59aaea4efce77e377c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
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
# arguments: #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16347 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16348 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #init_arg#16347, #init_arg#16348, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_ba1c0b17d7d34b1ab0614259d8ad7989(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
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
        v18[] := finch_size(v5,0)
        v19[] := finch_size(v5,1)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v19,v3,v13,v2
    end
end)

# block kernel 58
# arguments: ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_98e2d9a55b31455e8aa836c1e8d44525(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_5bce5eae77cd460b930c0a49df4db554(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_nnz#16352 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16313_to_sparse#16351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_to_sparse#16351, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_d36fc22566f448538d6da0ef2b737d89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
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
        v17[] := (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 61
# arguments: #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_c6da6bda6cf446ff890a9558a48cf6ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_b974125d68aa404f8eb41ce2d25b23cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#16313_stored#16353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_29135f5f7f204fd6a8046cb68297da53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_c65ea4b5a778461093d3406d399cd8fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##active#16313_use_dense#16350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16313_use_dense#16350, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_c66dc768da15430f92f431a20d1a518f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 66
# arguments: #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket_prev#16274, #D_reached#16301, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_c27de194899f430aa780236428cdbcb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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
# arguments: ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket_prev#16274, #D_reached#16301, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_8a573b7f4aed4c08879615c8abd6fd0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16301 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16274 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16298 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_dense#16349, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #D_bucket_prev#16274, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16307, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_7a186f53109046629888a0b07df8b513(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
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
# arguments: ##active#16313_in_dense#16349 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16313_in_alt#16354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16313_alt#16346, ##active#16313_in_alt#16354, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_5f18d176944b4f88911e6d45768fc908(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 70
# arguments: ##active#16313_alt#16346 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #hi#16300, #lo#16299, #start#16272, D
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
    Finch.@finch_kernel function kernel_7d08620936b4415f87abe63e3a4843a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_bd2d323a4ff041c8b0bcaaf120e7d151(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_nnz#16361 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16315_use_dense#16359 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16315_to_sparse#16360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_to_sparse#16360, ##active#16315_use_dense#16359, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_48c80da3f7444b00a248d81f028310f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 73
# arguments: #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_use_dense#16359 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_use_dense#16359, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_c17b3925dbbc416cb9a66f12f73ce381(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_7a690318b3864d3d916f3ab80e0f6bbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#16315_stored#16362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_use_dense#16359 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_use_dense#16359, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_2ecadb65bb3f482285c1cc9edd3c31f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 76
# arguments: ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_use_dense#16359 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_use_dense#16359, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_3afde997b7944f579bfc0d70b99ba0eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##active#16315_use_dense#16359 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, ##active#16315_use_dense#16359, #D_bucket#16273, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_0642325b934346e4a44f7e75af7d6ede(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 78
# arguments: #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_reached_heavy#16304, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_e2f69a1893d442e7ae55733c64cd4416(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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
# arguments: ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16273 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #D_reached_heavy#16304, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_79c24b24663743c994a5bcb805e58a58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16304 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#16296 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16272 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16271 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16273_prev#16314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_alt#16355 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16279 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#16297 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16308 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16273_prev#16314, ##active#16315_alt#16355, ##active#16315_in_dense#16358, #G_H#16282, #G_L#16279, #active#16313, #active#16315, #bucket#16296, #condition#16308, #delta#16271, #start#16272, D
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
    Finch.@finch_kernel function kernel_354cdd05c5a543c58ba6b2f9451dfd58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#16315_in_dense#16358 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16315_in_alt#16363 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16315_in_alt#16363, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_483f8c5620cc496899171618501e4216(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 82
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16391 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16391, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c01ac7c994ea40049d2938f227d4801b(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16326 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16327 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16316, #init_arg#16326, #init_arg#16327, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_891a93675e504879891807b068c2ab60(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16365 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16366 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16316, #init_arg#16365, #init_arg#16366, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_912ab337a1dd413ab512a7b035ba4f76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v4[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v15
            for v21 = 1:v16
                v0[v21,v20] <<min>>= v4[v21,v20]
            end
        end
        v5[] := finch_size(v2,0)
        v6[] := finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 85
# arguments: ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16382 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16317_alt#16364, ##active#16317_in_dense#16367, #D_prev#16316, #changed#16382, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_66a8f6ef1f1a45e090911dc9b97b2acd(v0,v1,v2,v3,v4,v5)
        v4[] := true
        v5[] := true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 86
# arguments: #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#16373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16317_alt#16364, ##active#16317_in_dense#16367, #D_prev#16316, #active#16317, #changed#16373, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v13 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_94664320ab944bd08b33e5da51b14deb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v16,v17,v18,v19)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21,v20],v1[v21,v20]),v1[v21,v20],Inf)
            end
        end
        for v22 = 1:v16
            for v23 = 1:v17
                if !isequal(v5[v23,v22],Inf)
                    v0[v23,v22] := v1[v23,v22]
                end
            end
        end
        v6 .= Inf
        for v24 = 1:v16
            for v25 = 1:v17
                if !isequal(v5[v25,v24],Inf)
                    for v26 = 1:v13
                        v6[v26,v24] <<min>>= (v5[v25,v24] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v18
            for v28 = 1:v19
                v1[v28,v27] <<min>>= v6[v28,v27]
            end
        end
        v7[] := true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 87
# arguments: #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_in_dense#16367, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_01cf7f88aae14e2988664d9e84468b24(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 88
# arguments: #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_nnz#16370 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16317_use_dense#16368 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16317_to_sparse#16369 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_to_sparse#16369, ##active#16317_use_dense#16368, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_fcdf981553094d9d89543220dacff3d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
        v5 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22,v21],v1[v22,v21]),v1[v22,v21],Inf)
            end
        end
        v6 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v6[] += !isequal(v5[v24,v23],Inf)
            end
        end
        v7[] := (v6[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 89
# arguments: #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_use_dense#16368 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_use_dense#16368, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_a62fc1838dd04641b429d158b56622ea(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                if !isequal(v0[v20,v19],Inf)
                    v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
                end
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 90
# arguments: #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_5dc731be6aff4b349ec431396b643daa(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 91
# arguments: ##active#16317_stored#16371 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_use_dense#16368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_use_dense#16368, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e46833bb40d14650a11d9f77e692bd9d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 92
# arguments: ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_use_dense#16368 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_use_dense#16368, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f4e4f32e142143c0a08f2acaae4e2b1f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 93
# arguments: ##active#16317_use_dense#16368 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_in_dense#16367, ##active#16317_use_dense#16368, #D_prev#16316, #active#16317, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_95985932f0534470bf38db862e5a28c4(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 94
# arguments: #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_in_dense#16367, #D_prev#16316, #active#16317, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_3bf0537412b144eabf237a208eeee5e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 95
# arguments: ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16316_prev#16374, ##active#16317_alt#16364, ##active#16317_in_dense#16367, #D_prev#16316, #active#16317, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5d89212f5ffc42ef9e5c093f15f0232f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_prev#16374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_alt#16364 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16316_changed#16377 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#16381 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16317_alt#16364, ##active#16317_in_dense#16367, #D_prev#16316, #active#16317, #changed#16373, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_65211e0ce0954bb6bb96f616fb88aa3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v25 = 1:v13
            for v26 = 1:v14
                v0[v26,v25] <<min>>= v1[v26,v25]
            end
        end
        v8 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                v8[] |= !isequal(v2[v28,v27],v3[v28,v27])
            end
        end
        v9 .= false
        for v29 = 1:v11
            for v30 = 1:v12
                v9[] |= !isequal(v0[v30,v29],v2[v30,v29])
            end
        end
        v10[] := Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 97
# arguments: ##active#16317_in_dense#16367 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16317_in_alt#16372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16317_in_alt#16372, D
# reuses kernel_483f8c5620cc496899171618501e4216

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_16310, _condition_16311, _delta_16271, _start_16272, _init_arg_16275, _init_arg_16276, _D_bucket_16273, _ok_16285, _condition_16309, _bucket_16286, _remaining_16287, _condition_16295, _init_arg_16318, _init_arg_16319, _active_16312, _lo_16289, _hi_16290, _count_16288, _condition_16294, _D_bucket_prev_16274, _D_reached_16291, _init_arg_16329, _init_arg_16330, __active_16312_alt_16328, __active_16312_in_dense_16331, __active_16312_nnz_16334, __active_16312_use_dense_16332, __active_16312_to_sparse_16333, __active_16312_stored_16335, __active_16312_in_alt_16336, _G_L_16279, _G_H_16282, _bucket_16296, _remaining_16297, _condition_16308, _lo_16299, _hi_16300, _count_16298, _condition_16307, _init_arg_16322, _init_arg_16323, _active_16313, _D_reached_16301, _init_arg_16338, _init_arg_16339, __active_16313_alt_16337, __active_16313_in_dense_16340, __active_16313_nnz_16343, __active_16313_use_dense_16341, __active_16313_to_sparse_16342, __active_16313_stored_16344, __active_16313_in_alt_16345, __D_bucket_16273_prev_16314, _init_arg_16324, _init_arg_16325, _active_16315, _D_reached_heavy_16304, _init_arg_16320, _init_arg_16321, _init_arg_16356, _init_arg_16357, __active_16315_alt_16355, __active_16315_in_dense_16358, _init_arg_16347, _init_arg_16348, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16313_nnz_16352, __active_16313_use_dense_16350, __active_16313_to_sparse_16351, __active_16313_stored_16353, __active_16313_in_alt_16354, __active_16315_nnz_16361, __active_16315_use_dense_16359, __active_16315_to_sparse_16360, __active_16315_stored_16362, __active_16315_in_alt_16363, _changed_16391, _D_prev_16316, _init_arg_16326, _init_arg_16327, _active_16317, D_new, _init_arg_16365, _init_arg_16366, __active_16317_alt_16364, __active_16317_in_dense_16367, _changed_16382, _changed_16373, __D_prev_16316_prev_16374, __active_16317_nnz_16370, __active_16317_use_dense_16368, __active_16317_to_sparse_16369, __active_16317_stored_16371, __D_prev_16316_changed_16377, _D_changed_16381, __active_16317_in_alt_16372
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_16310 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16311 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16311, D, G, ) = kernel_db0d57b960184f9db5016160b8412715(S, G, D, _ok_16310, _condition_16311, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_16310 = glam_release!(_ok_16310, glam_args)
    if _condition_16311[]
        _condition_16311 = glam_release!(_condition_16311, glam_args)
        _delta_16271 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16272 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_16275 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_16276 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_16271, _init_arg_16275, _init_arg_16276, _start_16272, D, G, ) = kernel_d5089eab310849ebace765deac59d110(D, G, _delta_16271, _start_16272, _init_arg_16275, _init_arg_16276, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_16273 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16275[]) * Int(_init_arg_16276[]))), Int(_init_arg_16276[])), Int(_init_arg_16275[])))
        _init_arg_16275 = glam_release!(_init_arg_16275, glam_args)
        _init_arg_16276 = glam_release!(_init_arg_16276, glam_args)
        _ok_16285 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_16273, _condition_16309, _delta_16271, _start_16272, D, G, ) = kernel_4827953309ef4a0c8aea94d477918b81(G, _delta_16271, _D_bucket_16273, _start_16272, D, _ok_16285, _condition_16309, finch_size(G, 0), finch_size(G, 1))
        _ok_16285 = glam_release!(_ok_16285, glam_args)
        if _condition_16309[]
            _condition_16309 = glam_release!(_condition_16309, glam_args)
            _bucket_16286 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16287 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16295 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_16318 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_16319 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_16286, _condition_16295, _delta_16271, _init_arg_16318, _init_arg_16319, _start_16272, D, G, ) = kernel_1da8c1f4d55d4155858f93601944f60e(_D_bucket_16273, _delta_16271, _start_16272, D, G, _bucket_16286, _remaining_16287, _condition_16295, _init_arg_16318, _init_arg_16319)
            _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
            _remaining_16287 = glam_release!(_remaining_16287, glam_args)
            _active_16312 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16318[]) * Int(_init_arg_16319[]))), Int(_init_arg_16319[])), Int(_init_arg_16318[])))
            _init_arg_16318 = glam_release!(_init_arg_16318, glam_args)
            _init_arg_16319 = glam_release!(_init_arg_16319, glam_args)
            while _condition_16295[]
                _condition_16295 = glam_release!(_condition_16295, glam_args)
                _lo_16289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16290 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_16288 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16273, _active_16312, _bucket_16286, _condition_16294, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_db731759037c4c0eb9f9ff3bc2e5b01e(_start_16272, _bucket_16286, _delta_16271, D, _active_16312, G, _lo_16289, _hi_16290, _D_bucket_16273, _count_16288, _condition_16294, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                _count_16288 = glam_release!(_count_16288, glam_args)
                while _condition_16294[]
                    _condition_16294 = glam_release!(_condition_16294, glam_args)
                    _D_bucket_prev_16274 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                    _D_reached_16291 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                    _count_16288 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16329 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_16330 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_bucket_prev_16274, _D_bucket_16273 = _D_bucket_16273, _D_bucket_prev_16274
                    (_D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _condition_16294, _delta_16271, _hi_16290, _init_arg_16329, _init_arg_16330, _lo_16289, _start_16272, D, G, ) = kernel_62ddf6902bfd4cf2a06a8354c9e4a605(_D_bucket_16273, G, D, _lo_16289, _hi_16290, _active_16312, _bucket_16286, _delta_16271, _start_16272, _D_bucket_prev_16274, _D_reached_16291, _count_16288, _condition_16294, _init_arg_16329, _init_arg_16330, finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_reached_16291, 0), finch_size(_D_reached_16291, 1))
                    _D_reached_16291 = glam_release!(_D_reached_16291, glam_args)
                    _count_16288 = glam_release!(_count_16288, glam_args)
                    __active_16312_alt_16328 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16329[]) * Int(_init_arg_16330[]))), Int(_init_arg_16330[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16329[]) + 1)), zeros(Bool, Int(_init_arg_16329[]) * Int(_init_arg_16330[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16329[])))
                    _init_arg_16329 = glam_release!(_init_arg_16329, glam_args)
                    _init_arg_16330 = glam_release!(_init_arg_16330, glam_args)
                    __active_16312_in_dense_16331 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16312_alt_16328, __active_16312_in_dense_16331, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _condition_16294, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_7abddd87f7ba4466a989f9f4ad603323(__active_16312_alt_16328, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _condition_16294, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, __active_16312_in_dense_16331)
                    while _condition_16294[]
                        _condition_16294 = glam_release!(_condition_16294, glam_args)
                        _active_16312 = glam_release!(_active_16312, glam_args)
                        _active_16312 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                        _D_reached_16291 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                        _count_16288 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16312_alt_16328, __active_16312_in_dense_16331, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _condition_16294, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_e7ece3c64d8240b68b1c7db9f32bfcf9(_D_bucket_prev_16274, _D_bucket_16273, G, D, _lo_16289, _hi_16290, __active_16312_alt_16328, __active_16312_in_dense_16331, _bucket_16286, _delta_16271, _start_16272, _active_16312, _D_reached_16291, _count_16288, _condition_16294, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_16312, 0), finch_size(_active_16312, 1), finch_size(_D_reached_16291, 0), finch_size(_D_reached_16291, 1))
                        _D_reached_16291 = glam_release!(_D_reached_16291, glam_args)
                        _count_16288 = glam_release!(_count_16288, glam_args)
                        while _condition_16294[]
                            _condition_16294 = glam_release!(_condition_16294, glam_args)
                            if __active_16312_in_dense_16331[]
                                __active_16312_in_dense_16331 = glam_release!(__active_16312_in_dense_16331, glam_args)
                                _active_16312 = glam_release!(_active_16312, glam_args)
                                _active_16312 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                __active_16312_nnz_16334 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_16312_use_dense_16332 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16312_to_sparse_16333 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16312_alt_16328, __active_16312_to_sparse_16333, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_e05b89cd66054bd58614aea499cf9c17(_D_bucket_prev_16274, _D_bucket_16273, __active_16312_alt_16328, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, _active_16312, __active_16312_nnz_16334, __active_16312_use_dense_16332, __active_16312_to_sparse_16333, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_active_16312, 0), finch_size(_active_16312, 1))
                                __active_16312_nnz_16334 = glam_release!(__active_16312_nnz_16334, glam_args)
                                if __active_16312_to_sparse_16333[]
                                    __active_16312_to_sparse_16333 = glam_release!(__active_16312_to_sparse_16333, glam_args)
                                    __active_16312_alt_16328 = glam_release!(__active_16312_alt_16328, glam_args)
                                    __active_16312_alt_16328 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16312, 0), finch_size(_active_16312, 1), ))
                                    (__active_16312_alt_16328, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_7efb5d3499c4445f886646b57c22c4dd(_active_16312, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, __active_16312_alt_16328, finch_size(_active_16312, 0), finch_size(_active_16312, 1))
                                else
                                    __active_16312_to_sparse_16333 = glam_release!(__active_16312_to_sparse_16333, glam_args)
                                end
                            else
                                __active_16312_in_dense_16331 = glam_release!(__active_16312_in_dense_16331, glam_args)
                                __active_16312_alt_16328 = glam_release!(__active_16312_alt_16328, glam_args)
                                __active_16312_alt_16328 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                (__active_16312_alt_16328, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_0dc749583ce04c138e7589008346fd4f(_D_bucket_prev_16274, _D_bucket_16273, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, __active_16312_alt_16328, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1))
                                __active_16312_stored_16335 = glam_dimension_size(__active_16312_alt_16328, 1)
                                __active_16312_use_dense_16332 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16312_alt_16328, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_40546ab837834875bff80fefeb884966(__active_16312_stored_16335, __active_16312_alt_16328, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, __active_16312_use_dense_16332)
                                __active_16312_stored_16335 = glam_release!(__active_16312_stored_16335, glam_args)
                                if __active_16312_use_dense_16332[]
                                    _active_16312 = glam_release!(_active_16312, glam_args)
                                    _active_16312 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16312_alt_16328, 0), finch_size(__active_16312_alt_16328, 1), ))
                                    (__active_16312_alt_16328, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_1c593f5547954ef7a6e50174f7c927cb(__active_16312_alt_16328, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, _active_16312, finch_size(__active_16312_alt_16328, 0), finch_size(__active_16312_alt_16328, 1))
                                end
                            end
                            __active_16312_in_dense_16331 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16312_alt_16328, __active_16312_in_dense_16331, __active_16312_use_dense_16332, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_9f8bf989d6fb4c629df1db52f265bab6(__active_16312_use_dense_16332, __active_16312_alt_16328, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, __active_16312_in_dense_16331)
                            if __active_16312_use_dense_16332[]
                                __active_16312_use_dense_16332 = glam_release!(__active_16312_use_dense_16332, glam_args)
                                _D_reached_16291 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16312, 0), finch_size(G, 1), ))
                                (__active_16312_alt_16328, __active_16312_in_dense_16331, _D_bucket_prev_16274, _D_reached_16291, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_bdafdcf385f34cbb8db84c65c6982f4d(_active_16312, _D_bucket_16273, _D_bucket_prev_16274, G, __active_16312_alt_16328, __active_16312_in_dense_16331, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, _D_reached_16291, finch_size(_active_16312, 0), finch_size(_active_16312, 1), finch_size(G, 1))
                                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                            else
                                __active_16312_use_dense_16332 = glam_release!(__active_16312_use_dense_16332, glam_args)
                                _D_reached_16291 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16312_alt_16328, 0), finch_size(G, 1), ))
                                (__active_16312_alt_16328, __active_16312_in_dense_16331, _D_bucket_prev_16274, _D_reached_16291, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_b5f2ba9c572241bfb7454b8a207c7c17(__active_16312_alt_16328, _D_bucket_16273, _D_bucket_prev_16274, G, __active_16312_in_dense_16331, _active_16312, _bucket_16286, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, _D_reached_16291, finch_size(__active_16312_alt_16328, 0), finch_size(__active_16312_alt_16328, 1), finch_size(G, 1))
                                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                            end
                            _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_16288 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_16294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16312_alt_16328, __active_16312_in_dense_16331, _D_bucket_16273, _D_bucket_prev_16274, _active_16312, _bucket_16286, _condition_16294, _delta_16271, _hi_16290, _lo_16289, _start_16272, D, G, ) = kernel_2dd3b1e1ab8046bf9104f2d3ca079b53(D, _D_reached_16291, _lo_16289, _hi_16290, _D_bucket_prev_16274, __active_16312_alt_16328, __active_16312_in_dense_16331, _active_16312, _bucket_16286, _delta_16271, _start_16272, G, _D_bucket_16273, _count_16288, _condition_16294, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16291, 0), finch_size(_D_reached_16291, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                            _D_reached_16291 = glam_release!(_D_reached_16291, glam_args)
                            _count_16288 = glam_release!(_count_16288, glam_args)
                        end
                        _condition_16294 = glam_release!(_condition_16294, glam_args)
                        break
                    end
                    _condition_16294 = glam_release!(_condition_16294, glam_args)
                    __active_16312_in_alt_16336 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16312_alt_16328, __active_16312_in_alt_16336, _active_16312, _bucket_16286, _delta_16271, _start_16272, D, G, ) = kernel_3150441d65d44f2587505281387b1099(__active_16312_in_dense_16331, __active_16312_alt_16328, _active_16312, _bucket_16286, _delta_16271, _start_16272, D, G, __active_16312_in_alt_16336)
                    __active_16312_in_dense_16331 = glam_release!(__active_16312_in_dense_16331, glam_args)
                    _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                    _D_bucket_prev_16274 = glam_release!(_D_bucket_prev_16274, glam_args)
                    _hi_16290 = glam_release!(_hi_16290, glam_args)
                    _lo_16289 = glam_release!(_lo_16289, glam_args)
                    if __active_16312_in_alt_16336[]
                        __active_16312_in_alt_16336 = glam_release!(__active_16312_in_alt_16336, glam_args)
                        _active_16312 = glam_release!(_active_16312, glam_args)
                        _active_16312 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16312_alt_16328, 0), finch_size(__active_16312_alt_16328, 1), ))
                        (_active_16312, _bucket_16286, _delta_16271, _start_16272, D, G, ) = kernel_97ffec2afdbc4b02962d365281a50e90(__active_16312_alt_16328, _bucket_16286, _delta_16271, _start_16272, D, G, _active_16312, finch_size(__active_16312_alt_16328, 0), finch_size(__active_16312_alt_16328, 1))
                        __active_16312_alt_16328 = glam_release!(__active_16312_alt_16328, glam_args)
                    else
                        __active_16312_in_alt_16336 = glam_release!(__active_16312_in_alt_16336, glam_args)
                        __active_16312_alt_16328 = glam_release!(__active_16312_alt_16328, glam_args)
                    end
                    break
                end
                _condition_16294 = glam_release!(_condition_16294, glam_args)
                _remaining_16287 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16295 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_16312, _bucket_16286, _condition_16295, _delta_16271, _start_16272, D, G, ) = kernel_b734a4e7a7fd4eda9c9f88275154cda9(_bucket_16286, D, _start_16272, _delta_16271, _active_16312, G, _remaining_16287, _condition_16295, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                _hi_16290 = glam_release!(_hi_16290, glam_args)
                _lo_16289 = glam_release!(_lo_16289, glam_args)
                _remaining_16287 = glam_release!(_remaining_16287, glam_args)
            end
            _condition_16295 = glam_release!(_condition_16295, glam_args)
            _active_16312 = glam_release!(_active_16312, glam_args)
            _bucket_16286 = glam_release!(_bucket_16286, glam_args)
            _delta_16271 = glam_release!(_delta_16271, glam_args)
            _start_16272 = glam_release!(_start_16272, glam_args)
        else
            _condition_16309 = glam_release!(_condition_16309, glam_args)
            _G_L_16279 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16282 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16296 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16297 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16282, _G_L_16279, _bucket_16296, _condition_16308, _delta_16271, _start_16272, D, ) = kernel_a6029ade5fe7412c95289f710302743b(_delta_16271, G, _start_16272, D, _G_L_16279, _G_H_16282, _bucket_16296, _remaining_16297, _condition_16308, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
            _remaining_16297 = glam_release!(_remaining_16297, glam_args)
            while _condition_16308[]
                _condition_16308 = glam_release!(_condition_16308, glam_args)
                _lo_16299 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16300 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16273, _G_H_16282, _G_L_16279, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_aa742df86685417a8b49d82c2b7d193d(_start_16272, _bucket_16296, _delta_16271, D, _G_H_16282, _G_L_16279, _lo_16299, _hi_16300, _D_bucket_16273, _count_16298, _condition_16307, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                _count_16298 = glam_release!(_count_16298, glam_args)
                while _condition_16307[]
                    _condition_16307 = glam_release!(_condition_16307, glam_args)
                    _D_bucket_prev_16274 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                    _init_arg_16322 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_16323 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _init_arg_16322, _init_arg_16323, _lo_16299, _start_16272, D, ) = kernel_ec4a896036e447928a051e8355a4b771(_D_bucket_16273, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_bucket_prev_16274, _init_arg_16322, _init_arg_16323, finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                    _active_16313 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16322[]) * Int(_init_arg_16323[]))), Int(_init_arg_16323[])), Int(_init_arg_16322[])))
                    _init_arg_16322 = glam_release!(_init_arg_16322, glam_args)
                    _init_arg_16323 = glam_release!(_init_arg_16323, glam_args)
                    _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                    _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16338 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_16339 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _init_arg_16338, _init_arg_16339, _lo_16299, _start_16272, D, ) = kernel_f3f12388e4d647499df9763a7a47e2ed(_D_bucket_16273, _G_L_16279, D, _lo_16299, _hi_16300, _D_bucket_prev_16274, _active_16313, _G_H_16282, _bucket_16296, _delta_16271, _start_16272, _D_reached_16301, _count_16298, _condition_16307, _init_arg_16338, _init_arg_16339, finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_L_16279, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1))
                    _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                    _active_16313 = glam_release!(_active_16313, glam_args)
                    _count_16298 = glam_release!(_count_16298, glam_args)
                    __active_16313_alt_16337 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16338[]) * Int(_init_arg_16339[]))), Int(_init_arg_16339[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16338[]) + 1)), zeros(Bool, Int(_init_arg_16338[]) * Int(_init_arg_16339[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16338[])))
                    _init_arg_16338 = glam_release!(_init_arg_16338, glam_args)
                    _init_arg_16339 = glam_release!(_init_arg_16339, glam_args)
                    __active_16313_in_dense_16340 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16313_alt_16337, __active_16313_in_dense_16340, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_87d73249c20d48e0ad5a46d674bf9515(__active_16313_alt_16337, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_dense_16340)
                    while _condition_16307[]
                        _condition_16307 = glam_release!(_condition_16307, glam_args)
                        _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                        _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                        _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16313_alt_16337, __active_16313_in_dense_16340, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_3a0afb31f45a4e26af4d239d9b52e0a8(_D_bucket_prev_16274, _D_bucket_16273, _G_L_16279, D, _lo_16299, _hi_16300, __active_16313_alt_16337, __active_16313_in_dense_16340, _G_H_16282, _bucket_16296, _delta_16271, _start_16272, _active_16313, _D_reached_16301, _count_16298, _condition_16307, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_L_16279, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_16313, 0), finch_size(_active_16313, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1))
                        _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                        _count_16298 = glam_release!(_count_16298, glam_args)
                        while _condition_16307[]
                            _condition_16307 = glam_release!(_condition_16307, glam_args)
                            if __active_16313_in_dense_16340[]
                                __active_16313_in_dense_16340 = glam_release!(__active_16313_in_dense_16340, glam_args)
                                _active_16313 = glam_release!(_active_16313, glam_args)
                                _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                __active_16313_nnz_16343 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_16313_use_dense_16341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16313_to_sparse_16342 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16313_alt_16337, __active_16313_to_sparse_16342, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_eb926525c972404899d3690acbd9c4a3(_D_bucket_prev_16274, _D_bucket_16273, __active_16313_alt_16337, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, __active_16313_nnz_16343, __active_16313_use_dense_16341, __active_16313_to_sparse_16342, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_active_16313, 0), finch_size(_active_16313, 1))
                                __active_16313_nnz_16343 = glam_release!(__active_16313_nnz_16343, glam_args)
                                if __active_16313_to_sparse_16342[]
                                    __active_16313_to_sparse_16342 = glam_release!(__active_16313_to_sparse_16342, glam_args)
                                    __active_16313_alt_16337 = glam_release!(__active_16313_alt_16337, glam_args)
                                    __active_16313_alt_16337 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16313, 0), finch_size(_active_16313, 1), ))
                                    (__active_16313_alt_16337, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_c7fc81d0072f4fd3b51f76a79e93a5e5(_active_16313, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_alt_16337, finch_size(_active_16313, 0), finch_size(_active_16313, 1))
                                else
                                    __active_16313_to_sparse_16342 = glam_release!(__active_16313_to_sparse_16342, glam_args)
                                end
                            else
                                __active_16313_in_dense_16340 = glam_release!(__active_16313_in_dense_16340, glam_args)
                                __active_16313_alt_16337 = glam_release!(__active_16313_alt_16337, glam_args)
                                __active_16313_alt_16337 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                (__active_16313_alt_16337, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_c138044375af4252ae5814ffeb7558b1(_D_bucket_prev_16274, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_alt_16337, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1))
                                __active_16313_stored_16344 = glam_dimension_size(__active_16313_alt_16337, 1)
                                __active_16313_use_dense_16341 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16313_alt_16337, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_ac293af689644cb186ec9326c8a807a6(__active_16313_stored_16344, __active_16313_alt_16337, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_use_dense_16341)
                                __active_16313_stored_16344 = glam_release!(__active_16313_stored_16344, glam_args)
                                if __active_16313_use_dense_16341[]
                                    _active_16313 = glam_release!(_active_16313, glam_args)
                                    _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16313_alt_16337, 0), finch_size(__active_16313_alt_16337, 1), ))
                                    (__active_16313_alt_16337, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_9323b08aac4e4f899621a8f9d9b46d44(__active_16313_alt_16337, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, finch_size(__active_16313_alt_16337, 0), finch_size(__active_16313_alt_16337, 1))
                                end
                            end
                            __active_16313_in_dense_16340 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16313_alt_16337, __active_16313_in_dense_16340, __active_16313_use_dense_16341, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_ca6e46c85c8744868a09e40f02c3ca02(__active_16313_use_dense_16341, __active_16313_alt_16337, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_dense_16340)
                            if __active_16313_use_dense_16341[]
                                __active_16313_use_dense_16341 = glam_release!(__active_16313_use_dense_16341, glam_args)
                                _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16313, 0), finch_size(_G_L_16279, 1), ))
                                (__active_16313_alt_16337, __active_16313_in_dense_16340, _D_bucket_prev_16274, _D_reached_16301, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_e6626fe5fdcc4d05af634d4b04a7a3b6(_active_16313, _D_bucket_16273, _D_bucket_prev_16274, _G_L_16279, __active_16313_alt_16337, __active_16313_in_dense_16340, _G_H_16282, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_reached_16301, finch_size(_active_16313, 0), finch_size(_active_16313, 1), finch_size(_G_L_16279, 1))
                                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                            else
                                __active_16313_use_dense_16341 = glam_release!(__active_16313_use_dense_16341, glam_args)
                                _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16313_alt_16337, 0), finch_size(_G_L_16279, 1), ))
                                (__active_16313_alt_16337, __active_16313_in_dense_16340, _D_bucket_prev_16274, _D_reached_16301, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_f2f38742ba2e453c856215bda2c9541e(__active_16313_alt_16337, _D_bucket_16273, _D_bucket_prev_16274, _G_L_16279, __active_16313_in_dense_16340, _G_H_16282, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_reached_16301, finch_size(__active_16313_alt_16337, 0), finch_size(__active_16313_alt_16337, 1), finch_size(_G_L_16279, 1))
                                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                            end
                            _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16313_alt_16337, __active_16313_in_dense_16340, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_d082b8bbf75d420d99c3dbdafbab91f8(D, _D_reached_16301, _lo_16299, _hi_16300, _D_bucket_prev_16274, __active_16313_alt_16337, __active_16313_in_dense_16340, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _start_16272, _D_bucket_16273, _count_16298, _condition_16307, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                            _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                            _count_16298 = glam_release!(_count_16298, glam_args)
                        end
                        _condition_16307 = glam_release!(_condition_16307, glam_args)
                        break
                    end
                    _condition_16307 = glam_release!(_condition_16307, glam_args)
                    __active_16313_in_alt_16345 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16313_in_alt_16345, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_82ca6f378280493ca76f0754a74d1a32(__active_16313_in_dense_16340, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_alt_16345)
                    __active_16313_alt_16337 = glam_release!(__active_16313_alt_16337, glam_args)
                    __active_16313_in_dense_16340 = glam_release!(__active_16313_in_dense_16340, glam_args)
                    _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                    _D_bucket_prev_16274 = glam_release!(_D_bucket_prev_16274, glam_args)
                    _active_16313 = glam_release!(_active_16313, glam_args)
                    if __active_16313_in_alt_16345[]
                        __active_16313_in_alt_16345 = glam_release!(__active_16313_in_alt_16345, glam_args)
                    else
                        __active_16313_in_alt_16345 = glam_release!(__active_16313_in_alt_16345, glam_args)
                    end
                    break
                end
                _condition_16307 = glam_release!(_condition_16307, glam_args)
                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_16273_prev_16314 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_16324 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_16325 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_16273_prev_16314, _D_bucket_16273, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _init_arg_16324, _init_arg_16325, _start_16272, D, ) = kernel_6f54473e13c74384955822c05fa5b77c(D, _lo_16299, _hi_16300, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _start_16272, _D_bucket_16273, __D_bucket_16273_prev_16314, _init_arg_16324, _init_arg_16325, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                _hi_16300 = glam_release!(_hi_16300, glam_args)
                _lo_16299 = glam_release!(_lo_16299, glam_args)
                _active_16315 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16324[]) * Int(_init_arg_16325[]))), Int(_init_arg_16325[])), Int(_init_arg_16324[])))
                _init_arg_16324 = glam_release!(_init_arg_16324, glam_args)
                _init_arg_16325 = glam_release!(_init_arg_16325, glam_args)
                _D_reached_heavy_16304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16273, 0), finch_size(_G_H_16282, 1), ))
                _remaining_16297 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_16320 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_16321 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_16273_prev_16314, _G_H_16282, _G_L_16279, _active_16315, _bucket_16296, _condition_16308, _delta_16271, _init_arg_16320, _init_arg_16321, _start_16272, D, ) = kernel_25faf316724d487687977d4de9ff16ff(_D_bucket_16273, _G_H_16282, D, _bucket_16296, _start_16272, _delta_16271, __D_bucket_16273_prev_16314, _G_L_16279, _active_16315, _D_reached_heavy_16304, _remaining_16297, _condition_16308, _init_arg_16320, _init_arg_16321, finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_H_16282, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_16304, 0), finch_size(_D_reached_heavy_16304, 1))
                _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                _D_reached_heavy_16304 = glam_release!(_D_reached_heavy_16304, glam_args)
                _remaining_16297 = glam_release!(_remaining_16297, glam_args)
                _active_16313 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16320[]) * Int(_init_arg_16321[]))), Int(_init_arg_16321[])), Int(_init_arg_16320[])))
                _init_arg_16320 = glam_release!(_init_arg_16320, glam_args)
                _init_arg_16321 = glam_release!(_init_arg_16321, glam_args)
                _init_arg_16356 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_16357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_16273_prev_16314, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16308, _delta_16271, _init_arg_16356, _init_arg_16357, _start_16272, D, ) = kernel_89a4d8d8fb914af2a9821291ec5b9b5d(_active_16315, __D_bucket_16273_prev_16314, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16308, _delta_16271, _start_16272, D, _init_arg_16356, _init_arg_16357)
                _active_16315 = glam_release!(_active_16315, glam_args)
                __active_16315_alt_16355 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16356[]) * Int(_init_arg_16357[]))), Int(_init_arg_16357[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16356[]) + 1)), zeros(Bool, Int(_init_arg_16356[]) * Int(_init_arg_16357[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16356[])))
                _init_arg_16356 = glam_release!(_init_arg_16356, glam_args)
                _init_arg_16357 = glam_release!(_init_arg_16357, glam_args)
                __active_16315_in_dense_16358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16308, _delta_16271, _start_16272, D, ) = kernel_55bd491662dd4bb5b85e56fc3a0f9b11(__D_bucket_16273_prev_16314, __active_16315_alt_16355, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16308, _delta_16271, _start_16272, D, __active_16315_in_dense_16358)
                while _condition_16308[]
                    _condition_16308 = glam_release!(_condition_16308, glam_args)
                    _lo_16299 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16300 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_59eb62ebfd1949b4b7e2cc709c3406cd(_start_16272, _bucket_16296, _delta_16271, D, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _lo_16299, _hi_16300, _D_bucket_16273, _count_16298, _condition_16307, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                    _count_16298 = glam_release!(_count_16298, glam_args)
                    while _condition_16307[]
                        _condition_16307 = glam_release!(_condition_16307, glam_args)
                        _D_bucket_prev_16274 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                        _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                        _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_16347 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_16348 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_16274, _D_bucket_16273 = _D_bucket_16273, _D_bucket_prev_16274
                        (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _init_arg_16347, _init_arg_16348, _lo_16299, _start_16272, D, ) = kernel_5221a718e313459483966cd7c507dfd3(_D_bucket_16273, _G_L_16279, D, _lo_16299, _hi_16300, _active_16313, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _bucket_16296, _delta_16271, _start_16272, _D_bucket_prev_16274, _D_reached_16301, _count_16298, _condition_16307, _init_arg_16347, _init_arg_16348, finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_L_16279, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1))
                        _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                        _count_16298 = glam_release!(_count_16298, glam_args)
                        __active_16313_alt_16346 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16347[]) * Int(_init_arg_16348[]))), Int(_init_arg_16348[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16347[]) + 1)), zeros(Bool, Int(_init_arg_16347[]) * Int(_init_arg_16348[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16347[])))
                        _init_arg_16347 = glam_release!(_init_arg_16347, glam_args)
                        _init_arg_16348 = glam_release!(_init_arg_16348, glam_args)
                        __active_16313_in_dense_16349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_28bfec733698401f84af55a1e56a2a24(__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_dense_16349)
                        while _condition_16307[]
                            _condition_16307 = glam_release!(_condition_16307, glam_args)
                            _active_16313 = glam_release!(_active_16313, glam_args)
                            _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                            _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                            _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_15e7e40afc624361ac687951117b8532(_D_bucket_prev_16274, _D_bucket_16273, _G_L_16279, D, _lo_16299, _hi_16300, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _bucket_16296, _delta_16271, _start_16272, _active_16313, _D_reached_16301, _count_16298, _condition_16307, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_L_16279, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_16313, 0), finch_size(_active_16313, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1))
                            _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                            _count_16298 = glam_release!(_count_16298, glam_args)
                            while _condition_16307[]
                                _condition_16307 = glam_release!(_condition_16307, glam_args)
                                if __active_16313_in_dense_16349[]
                                    __active_16313_in_dense_16349 = glam_release!(__active_16313_in_dense_16349, glam_args)
                                    _active_16313 = glam_release!(_active_16313, glam_args)
                                    _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                    __active_16313_nnz_16352 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_16313_use_dense_16350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_16313_to_sparse_16351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_to_sparse_16351, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_74bf9e1847354df89724f66866e0f82d(_D_bucket_prev_16274, _D_bucket_16273, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, __active_16313_nnz_16352, __active_16313_use_dense_16350, __active_16313_to_sparse_16351, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_active_16313, 0), finch_size(_active_16313, 1))
                                    __active_16313_nnz_16352 = glam_release!(__active_16313_nnz_16352, glam_args)
                                    if __active_16313_to_sparse_16351[]
                                        __active_16313_to_sparse_16351 = glam_release!(__active_16313_to_sparse_16351, glam_args)
                                        __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                                        __active_16313_alt_16346 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16313, 0), finch_size(_active_16313, 1), ))
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_d2aa1eedcfc44c54ac0c9bc05e90beae(_active_16313, __D_bucket_16273_prev_16314, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_alt_16346, finch_size(_active_16313, 0), finch_size(_active_16313, 1))
                                    else
                                        __active_16313_to_sparse_16351 = glam_release!(__active_16313_to_sparse_16351, glam_args)
                                    end
                                else
                                    __active_16313_in_dense_16349 = glam_release!(__active_16313_in_dense_16349, glam_args)
                                    __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                                    __active_16313_alt_16346 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_64ab5307cee0472ca0152ae3657149d4(_D_bucket_prev_16274, _D_bucket_16273, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_alt_16346, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1))
                                    __active_16313_stored_16353 = glam_dimension_size(__active_16313_alt_16346, 1)
                                    __active_16313_use_dense_16350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_6ee6e99b33be4cba9e34b32251cb4d32(__active_16313_stored_16353, __active_16313_alt_16346, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_use_dense_16350)
                                    __active_16313_stored_16353 = glam_release!(__active_16313_stored_16353, glam_args)
                                    if __active_16313_use_dense_16350[]
                                        _active_16313 = glam_release!(_active_16313, glam_args)
                                        _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1), ))
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_4b4590452097434eb1a9451138276cc3(__active_16313_alt_16346, __D_bucket_16273_prev_16314, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1))
                                    end
                                end
                                __active_16313_in_dense_16349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_f1375187f22748228c936b1051c26234(__active_16313_use_dense_16350, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_dense_16349)
                                if __active_16313_use_dense_16350[]
                                    __active_16313_use_dense_16350 = glam_release!(__active_16313_use_dense_16350, glam_args)
                                    _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16313, 0), finch_size(_G_L_16279, 1), ))
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_prev_16274, _D_reached_16301, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_31cc361f3b234b98ad1d58885eb67a0c(_active_16313, _D_bucket_16273, _D_bucket_prev_16274, _G_L_16279, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_reached_16301, finch_size(_active_16313, 0), finch_size(_active_16313, 1), finch_size(_G_L_16279, 1))
                                    _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                                else
                                    __active_16313_use_dense_16350 = glam_release!(__active_16313_use_dense_16350, glam_args)
                                    _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16313_alt_16346, 0), finch_size(_G_L_16279, 1), ))
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_prev_16274, _D_reached_16301, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_e21bc856f7e2477ba2f0128ce82f6ced(__active_16313_alt_16346, _D_bucket_16273, _D_bucket_prev_16274, _G_L_16279, __D_bucket_16273_prev_16314, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_reached_16301, finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1), finch_size(_G_L_16279, 1))
                                    _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                                end
                                _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_d8c5e060417f410aab0b0ef8afe505d3(D, _D_reached_16301, _lo_16299, _hi_16300, _D_bucket_prev_16274, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _start_16272, _D_bucket_16273, _count_16298, _condition_16307, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                                _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                                _count_16298 = glam_release!(_count_16298, glam_args)
                            end
                            _condition_16307 = glam_release!(_condition_16307, glam_args)
                            break
                        end
                        _condition_16307 = glam_release!(_condition_16307, glam_args)
                        __active_16313_in_alt_16354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_alt_16354, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_b3d4571357f9495fb7d1f521aac84fae(__active_16313_in_dense_16349, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_alt_16354)
                        __active_16313_in_dense_16349 = glam_release!(__active_16313_in_dense_16349, glam_args)
                        _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                        _D_bucket_prev_16274 = glam_release!(_D_bucket_prev_16274, glam_args)
                        if __active_16313_in_alt_16354[]
                            __active_16313_in_alt_16354 = glam_release!(__active_16313_in_alt_16354, glam_args)
                            _active_16313 = glam_release!(_active_16313, glam_args)
                            _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1), ))
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_a3dd9fa7964f4fcdb42d15fe211b13ea(__active_16313_alt_16346, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1))
                            __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                        else
                            __active_16313_in_alt_16354 = glam_release!(__active_16313_in_alt_16354, glam_args)
                            __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                        end
                        break
                    end
                    _condition_16307 = glam_release!(_condition_16307, glam_args)
                    _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                    _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_16315 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_16304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_16297 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16308, _delta_16271, _start_16272, D, ) = kernel_3c7ec47ba95745e9a85a5ed7ff2c9f5b(D, _lo_16299, _hi_16300, __D_bucket_16273_prev_16314, _G_H_16282, _bucket_16296, _start_16272, _delta_16271, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_L_16279, _active_16313, _D_bucket_16273, _active_16315, _D_reached_heavy_16304, _remaining_16297, _condition_16308, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_16273_prev_16314, 0), finch_size(__D_bucket_16273_prev_16314, 1), finch_size(_G_H_16282, 1), finch_size(_active_16315, 0), finch_size(_active_16315, 1), finch_size(_D_reached_heavy_16304, 0), finch_size(_D_reached_heavy_16304, 1))
                    _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                    _D_reached_heavy_16304 = glam_release!(_D_reached_heavy_16304, glam_args)
                    _hi_16300 = glam_release!(_hi_16300, glam_args)
                    _lo_16299 = glam_release!(_lo_16299, glam_args)
                    _remaining_16297 = glam_release!(_remaining_16297, glam_args)
                    while _condition_16308[]
                        _condition_16308 = glam_release!(_condition_16308, glam_args)
                        _lo_16299 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_16300 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_456cb40db4a44a59aaea4efce77e377c(_start_16272, _bucket_16296, _delta_16271, D, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _lo_16299, _hi_16300, _D_bucket_16273, _count_16298, _condition_16307, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                        _count_16298 = glam_release!(_count_16298, glam_args)
                        while _condition_16307[]
                            _condition_16307 = glam_release!(_condition_16307, glam_args)
                            _D_bucket_prev_16274 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                            _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), ))
                            _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_16347 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_16348 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_16274, _D_bucket_16273 = _D_bucket_16273, _D_bucket_prev_16274
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _init_arg_16347, _init_arg_16348, _lo_16299, _start_16272, D, ) = kernel_ba1c0b17d7d34b1ab0614259d8ad7989(_D_bucket_16273, _G_L_16279, D, _lo_16299, _hi_16300, _active_16313, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _active_16315, _bucket_16296, _delta_16271, _start_16272, _D_bucket_prev_16274, _D_reached_16301, _count_16298, _condition_16307, _init_arg_16347, _init_arg_16348, finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_L_16279, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1))
                            _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                            _count_16298 = glam_release!(_count_16298, glam_args)
                            __active_16313_alt_16346 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16347[]) * Int(_init_arg_16348[]))), Int(_init_arg_16348[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16347[]) + 1)), zeros(Bool, Int(_init_arg_16347[]) * Int(_init_arg_16348[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16347[])))
                            _init_arg_16347 = glam_release!(_init_arg_16347, glam_args)
                            _init_arg_16348 = glam_release!(_init_arg_16348, glam_args)
                            __active_16313_in_dense_16349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_98e2d9a55b31455e8aa836c1e8d44525(__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_dense_16349)
                            while _condition_16307[]
                                _condition_16307 = glam_release!(_condition_16307, glam_args)
                                _active_16313 = glam_release!(_active_16313, glam_args)
                                _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_5bce5eae77cd460b930c0a49df4db554(_D_bucket_prev_16274, _D_bucket_16273, _G_L_16279, D, _lo_16299, _hi_16300, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _active_16315, _bucket_16296, _delta_16271, _start_16272, _active_16313, _D_reached_16301, _count_16298, _condition_16307, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1), finch_size(_G_L_16279, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_16313, 0), finch_size(_active_16313, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1))
                                _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                                _count_16298 = glam_release!(_count_16298, glam_args)
                                while _condition_16307[]
                                    _condition_16307 = glam_release!(_condition_16307, glam_args)
                                    if __active_16313_in_dense_16349[]
                                        __active_16313_in_dense_16349 = glam_release!(__active_16313_in_dense_16349, glam_args)
                                        _active_16313 = glam_release!(_active_16313, glam_args)
                                        _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                        __active_16313_nnz_16352 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_16313_use_dense_16350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_16313_to_sparse_16351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_to_sparse_16351, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_d36fc22566f448538d6da0ef2b737d89(_D_bucket_prev_16274, _D_bucket_16273, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, __active_16313_nnz_16352, __active_16313_use_dense_16350, __active_16313_to_sparse_16351, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), finch_size(_active_16313, 0), finch_size(_active_16313, 1))
                                        __active_16313_nnz_16352 = glam_release!(__active_16313_nnz_16352, glam_args)
                                        if __active_16313_to_sparse_16351[]
                                            __active_16313_to_sparse_16351 = glam_release!(__active_16313_to_sparse_16351, glam_args)
                                            __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                                            __active_16313_alt_16346 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16313, 0), finch_size(_active_16313, 1), ))
                                            (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_c6da6bda6cf446ff890a9558a48cf6ac(_active_16313, __D_bucket_16273_prev_16314, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_alt_16346, finch_size(_active_16313, 0), finch_size(_active_16313, 1))
                                        else
                                            __active_16313_to_sparse_16351 = glam_release!(__active_16313_to_sparse_16351, glam_args)
                                        end
                                    else
                                        __active_16313_in_dense_16349 = glam_release!(__active_16313_in_dense_16349, glam_args)
                                        __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                                        __active_16313_alt_16346 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1), ))
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_b974125d68aa404f8eb41ce2d25b23cc(_D_bucket_prev_16274, _D_bucket_16273, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_alt_16346, finch_size(_D_bucket_prev_16274, 0), finch_size(_D_bucket_prev_16274, 1))
                                        __active_16313_stored_16353 = glam_dimension_size(__active_16313_alt_16346, 1)
                                        __active_16313_use_dense_16350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_29135f5f7f204fd6a8046cb68297da53(__active_16313_stored_16353, __active_16313_alt_16346, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_use_dense_16350)
                                        __active_16313_stored_16353 = glam_release!(__active_16313_stored_16353, glam_args)
                                        if __active_16313_use_dense_16350[]
                                            _active_16313 = glam_release!(_active_16313, glam_args)
                                            _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1), ))
                                            (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_c65ea4b5a778461093d3406d399cd8fa(__active_16313_alt_16346, __D_bucket_16273_prev_16314, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1))
                                        end
                                    end
                                    __active_16313_in_dense_16349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16313_use_dense_16350, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_c66dc768da15430f92f431a20d1a518f(__active_16313_use_dense_16350, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_dense_16349)
                                    if __active_16313_use_dense_16350[]
                                        __active_16313_use_dense_16350 = glam_release!(__active_16313_use_dense_16350, glam_args)
                                        _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16313, 0), finch_size(_G_L_16279, 1), ))
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_prev_16274, _D_reached_16301, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_c27de194899f430aa780236428cdbcb0(_active_16313, _D_bucket_16273, _D_bucket_prev_16274, _G_L_16279, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_reached_16301, finch_size(_active_16313, 0), finch_size(_active_16313, 1), finch_size(_G_L_16279, 1))
                                        _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                                    else
                                        __active_16313_use_dense_16350 = glam_release!(__active_16313_use_dense_16350, glam_args)
                                        _D_reached_16301 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16313_alt_16346, 0), finch_size(_G_L_16279, 1), ))
                                        (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_prev_16274, _D_reached_16301, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_8a573b7f4aed4c08879615c8abd6fd0d(__active_16313_alt_16346, _D_bucket_16273, _D_bucket_prev_16274, _G_L_16279, __D_bucket_16273_prev_16314, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _D_reached_16301, finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1), finch_size(_G_L_16279, 1))
                                        _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                                    end
                                    _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_16298 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_16307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _D_bucket_prev_16274, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16307, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_7a186f53109046629888a0b07df8b513(D, _D_reached_16301, _lo_16299, _hi_16300, _D_bucket_prev_16274, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_dense_16349, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, _D_bucket_16273, _count_16298, _condition_16307, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16301, 0), finch_size(_D_reached_16301, 1), finch_size(_D_bucket_16273, 0), finch_size(_D_bucket_16273, 1))
                                    _D_reached_16301 = glam_release!(_D_reached_16301, glam_args)
                                    _count_16298 = glam_release!(_count_16298, glam_args)
                                end
                                _condition_16307 = glam_release!(_condition_16307, glam_args)
                                break
                            end
                            _condition_16307 = glam_release!(_condition_16307, glam_args)
                            __active_16313_in_alt_16354 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16313_in_alt_16354, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_5f18d176944b4f88911e6d45768fc908(__active_16313_in_dense_16349, __D_bucket_16273_prev_16314, __active_16313_alt_16346, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, __active_16313_in_alt_16354)
                            __active_16313_in_dense_16349 = glam_release!(__active_16313_in_dense_16349, glam_args)
                            _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                            _D_bucket_prev_16274 = glam_release!(_D_bucket_prev_16274, glam_args)
                            if __active_16313_in_alt_16354[]
                                __active_16313_in_alt_16354 = glam_release!(__active_16313_in_alt_16354, glam_args)
                                _active_16313 = glam_release!(_active_16313, glam_args)
                                _active_16313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1), ))
                                (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, ) = kernel_7d08620936b4415f87abe63e3a4843a9(__active_16313_alt_16346, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16315, _bucket_16296, _delta_16271, _hi_16300, _lo_16299, _start_16272, D, _active_16313, finch_size(__active_16313_alt_16346, 0), finch_size(__active_16313_alt_16346, 1))
                                __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                            else
                                __active_16313_in_alt_16354 = glam_release!(__active_16313_in_alt_16354, glam_args)
                                __active_16313_alt_16346 = glam_release!(__active_16313_alt_16346, glam_args)
                            end
                            break
                        end
                        _condition_16307 = glam_release!(_condition_16307, glam_args)
                        _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                        _D_bucket_16273 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_bd2d323a4ff041c8b0bcaaf120e7d151(D, _lo_16299, _hi_16300, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, _D_bucket_16273, finch_size(D, 0), finch_size(D, 1))
                        _hi_16300 = glam_release!(_hi_16300, glam_args)
                        _lo_16299 = glam_release!(_lo_16299, glam_args)
                        if __active_16315_in_dense_16358[]
                            __active_16315_in_dense_16358 = glam_release!(__active_16315_in_dense_16358, glam_args)
                            _active_16315 = glam_release!(_active_16315, glam_args)
                            _active_16315 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_16273_prev_16314, 0), finch_size(__D_bucket_16273_prev_16314, 1), ))
                            __active_16315_nnz_16361 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_16315_use_dense_16359 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_16315_to_sparse_16360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_to_sparse_16360, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_48c80da3f7444b00a248d81f028310f8(__D_bucket_16273_prev_16314, _D_bucket_16273, __active_16315_alt_16355, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _start_16272, D, _active_16315, __active_16315_nnz_16361, __active_16315_use_dense_16359, __active_16315_to_sparse_16360, finch_size(__D_bucket_16273_prev_16314, 0), finch_size(__D_bucket_16273_prev_16314, 1), finch_size(_active_16315, 0), finch_size(_active_16315, 1))
                            __active_16315_nnz_16361 = glam_release!(__active_16315_nnz_16361, glam_args)
                            if __active_16315_to_sparse_16360[]
                                __active_16315_to_sparse_16360 = glam_release!(__active_16315_to_sparse_16360, glam_args)
                                __active_16315_alt_16355 = glam_release!(__active_16315_alt_16355, glam_args)
                                __active_16315_alt_16355 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16315, 0), finch_size(_active_16315, 1), ))
                                (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_c17b3925dbbc416cb9a66f12f73ce381(_active_16315, __D_bucket_16273_prev_16314, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _start_16272, D, __active_16315_alt_16355, finch_size(_active_16315, 0), finch_size(_active_16315, 1))
                            else
                                __active_16315_to_sparse_16360 = glam_release!(__active_16315_to_sparse_16360, glam_args)
                            end
                        else
                            __active_16315_in_dense_16358 = glam_release!(__active_16315_in_dense_16358, glam_args)
                            __active_16315_alt_16355 = glam_release!(__active_16315_alt_16355, glam_args)
                            __active_16315_alt_16355 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_16273_prev_16314, 0), finch_size(__D_bucket_16273_prev_16314, 1), ))
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_7a690318b3864d3d916f3ab80e0f6bbe(__D_bucket_16273_prev_16314, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, __active_16315_alt_16355, finch_size(__D_bucket_16273_prev_16314, 0), finch_size(__D_bucket_16273_prev_16314, 1))
                            __active_16315_stored_16362 = glam_dimension_size(__active_16315_alt_16355, 1)
                            __active_16315_use_dense_16359 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_2ecadb65bb3f482285c1cc9edd3c31f5(__active_16315_stored_16362, __active_16315_alt_16355, __D_bucket_16273_prev_16314, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, __active_16315_use_dense_16359)
                            __active_16315_stored_16362 = glam_release!(__active_16315_stored_16362, glam_args)
                            if __active_16315_use_dense_16359[]
                                _active_16315 = glam_release!(_active_16315, glam_args)
                                _active_16315 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16315_alt_16355, 0), finch_size(__active_16315_alt_16355, 1), ))
                                (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_3afde997b7944f579bfc0d70b99ba0eb(__active_16315_alt_16355, __D_bucket_16273_prev_16314, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _start_16272, D, _active_16315, finch_size(__active_16315_alt_16355, 0), finch_size(__active_16315_alt_16355, 1))
                            end
                        end
                        __active_16315_in_dense_16358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, __active_16315_use_dense_16359, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_0642325b934346e4a44f7e75af7d6ede(__active_16315_use_dense_16359, __D_bucket_16273_prev_16314, __active_16315_alt_16355, _D_bucket_16273, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, __active_16315_in_dense_16358)
                        if __active_16315_use_dense_16359[]
                            __active_16315_use_dense_16359 = glam_release!(__active_16315_use_dense_16359, glam_args)
                            _D_reached_heavy_16304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16315, 0), finch_size(_G_H_16282, 1), ))
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_reached_heavy_16304, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_e2f69a1893d442e7ae55733c64cd4416(_active_16315, _D_bucket_16273, __D_bucket_16273_prev_16314, _G_H_16282, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_L_16279, _active_16313, _bucket_16296, _delta_16271, _start_16272, D, _D_reached_heavy_16304, finch_size(_active_16315, 0), finch_size(_active_16315, 1), finch_size(_G_H_16282, 1))
                            _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                        else
                            __active_16315_use_dense_16359 = glam_release!(__active_16315_use_dense_16359, glam_args)
                            _D_reached_heavy_16304 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16315_alt_16355, 0), finch_size(_G_H_16282, 1), ))
                            (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _D_reached_heavy_16304, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, ) = kernel_79c24b24663743c994a5bcb805e58a58(__active_16315_alt_16355, _D_bucket_16273, __D_bucket_16273_prev_16314, _G_H_16282, __active_16315_in_dense_16358, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _delta_16271, _start_16272, D, _D_reached_heavy_16304, finch_size(__active_16315_alt_16355, 0), finch_size(__active_16315_alt_16355, 1), finch_size(_G_H_16282, 1))
                            _D_bucket_16273 = glam_release!(_D_bucket_16273, glam_args)
                        end
                        _remaining_16297 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _bucket_16296, _condition_16308, _delta_16271, _start_16272, D, ) = kernel_354cdd05c5a543c58ba6b2f9451dfd58(D, _D_reached_heavy_16304, _bucket_16296, _start_16272, _delta_16271, __D_bucket_16273_prev_16314, __active_16315_alt_16355, __active_16315_in_dense_16358, _G_H_16282, _G_L_16279, _active_16313, _active_16315, _remaining_16297, _condition_16308, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_16304, 0), finch_size(_D_reached_heavy_16304, 1))
                        _D_reached_heavy_16304 = glam_release!(_D_reached_heavy_16304, glam_args)
                        _remaining_16297 = glam_release!(_remaining_16297, glam_args)
                    end
                    _condition_16308 = glam_release!(_condition_16308, glam_args)
                    break
                end
                _condition_16308 = glam_release!(_condition_16308, glam_args)
                __active_16315_in_alt_16363 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16315_in_alt_16363, D, ) = kernel_483f8c5620cc496899171618501e4216(__active_16315_in_dense_16358, D, __active_16315_in_alt_16363)
                __D_bucket_16273_prev_16314 = glam_release!(__D_bucket_16273_prev_16314, glam_args)
                __active_16315_alt_16355 = glam_release!(__active_16315_alt_16355, glam_args)
                __active_16315_in_dense_16358 = glam_release!(__active_16315_in_dense_16358, glam_args)
                _G_H_16282 = glam_release!(_G_H_16282, glam_args)
                _G_L_16279 = glam_release!(_G_L_16279, glam_args)
                _active_16313 = glam_release!(_active_16313, glam_args)
                _active_16315 = glam_release!(_active_16315, glam_args)
                _bucket_16296 = glam_release!(_bucket_16296, glam_args)
                _delta_16271 = glam_release!(_delta_16271, glam_args)
                _start_16272 = glam_release!(_start_16272, glam_args)
                if __active_16315_in_alt_16363[]
                    __active_16315_in_alt_16363 = glam_release!(__active_16315_in_alt_16363, glam_args)
                else
                    __active_16315_in_alt_16363 = glam_release!(__active_16315_in_alt_16363, glam_args)
                end
                break
            end
            _condition_16308 = glam_release!(_condition_16308, glam_args)
            _G_H_16282 = glam_release!(_G_H_16282, glam_args)
            _G_L_16279 = glam_release!(_G_L_16279, glam_args)
            _bucket_16296 = glam_release!(_bucket_16296, glam_args)
            _delta_16271 = glam_release!(_delta_16271, glam_args)
            _start_16272 = glam_release!(_start_16272, glam_args)
        end
    else
        _condition_16311 = glam_release!(_condition_16311, glam_args)
        _changed_16391 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16391, D, G, ) = kernel_c01ac7c994ea40049d2938f227d4801b(D, G, _changed_16391)
        while _changed_16391[]
            _changed_16391 = glam_release!(_changed_16391, glam_args)
            _D_prev_16316 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_16326 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_16327 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_16316, _init_arg_16326, _init_arg_16327, D, G, ) = kernel_891a93675e504879891807b068c2ab60(D, G, _D_prev_16316, _init_arg_16326, _init_arg_16327, finch_size(D, 0), finch_size(D, 1))
            _active_16317 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16326[]) * Int(_init_arg_16327[]))), Int(_init_arg_16327[])), Int(_init_arg_16326[])))
            _init_arg_16326 = glam_release!(_init_arg_16326, glam_args)
            _init_arg_16327 = glam_release!(_init_arg_16327, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_16365 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_16366 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_16316, _init_arg_16365, _init_arg_16366, D, G, ) = kernel_912ab337a1dd413ab512a7b035ba4f76(D, G, _active_16317, _D_prev_16316, D_new, _init_arg_16365, _init_arg_16366, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_16317 = glam_release!(_active_16317, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_16317_alt_16364 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16365[]) * Int(_init_arg_16366[]))), Int(_init_arg_16366[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16365[]) + 1)), zeros(Bool, Int(_init_arg_16365[]) * Int(_init_arg_16366[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16365[])))
            _init_arg_16365 = glam_release!(_init_arg_16365, glam_args)
            _init_arg_16366 = glam_release!(_init_arg_16366, glam_args)
            __active_16317_in_dense_16367 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16382 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16317_alt_16364, __active_16317_in_dense_16367, _D_prev_16316, _changed_16382, D, G, ) = kernel_66a8f6ef1f1a45e090911dc9b97b2acd(__active_16317_alt_16364, _D_prev_16316, D, G, __active_16317_in_dense_16367, _changed_16382)
            while _changed_16382[]
                _changed_16382 = glam_release!(_changed_16382, glam_args)
                _active_16317 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), ))
                _changed_16373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16317_alt_16364, __active_16317_in_dense_16367, _D_prev_16316, _active_16317, _changed_16373, D, G, ) = kernel_94664320ab944bd08b33e5da51b14deb(_D_prev_16316, D, G, __active_16317_alt_16364, __active_16317_in_dense_16367, _active_16317, D_new, _changed_16373, finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), finch_size(G, 1), finch_size(_active_16317, 0), finch_size(_active_16317, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                while _changed_16373[]
                    _changed_16373 = glam_release!(_changed_16373, glam_args)
                    __D_prev_16316_prev_16374 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), ))
                    (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_in_dense_16367, _D_prev_16316, _active_16317, D, G, ) = kernel_01cf7f88aae14e2988664d9e84468b24(_D_prev_16316, __active_16317_alt_16364, __active_16317_in_dense_16367, _active_16317, D, G, __D_prev_16316_prev_16374, finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1))
                    if __active_16317_in_dense_16367[]
                        __active_16317_in_dense_16367 = glam_release!(__active_16317_in_dense_16367, glam_args)
                        _active_16317 = glam_release!(_active_16317, glam_args)
                        _active_16317 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), ))
                        __active_16317_nnz_16370 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_16317_use_dense_16368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_16317_to_sparse_16369 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_to_sparse_16369, __active_16317_use_dense_16368, _D_prev_16316, _active_16317, D, G, ) = kernel_fcdf981553094d9d89543220dacff3d5(_D_prev_16316, D, __D_prev_16316_prev_16374, __active_16317_alt_16364, G, _active_16317, __active_16317_nnz_16370, __active_16317_use_dense_16368, __active_16317_to_sparse_16369, finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), finch_size(_active_16317, 0), finch_size(_active_16317, 1))
                        __active_16317_nnz_16370 = glam_release!(__active_16317_nnz_16370, glam_args)
                        if __active_16317_to_sparse_16369[]
                            __active_16317_to_sparse_16369 = glam_release!(__active_16317_to_sparse_16369, glam_args)
                            __active_16317_alt_16364 = glam_release!(__active_16317_alt_16364, glam_args)
                            __active_16317_alt_16364 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16317, 0), finch_size(_active_16317, 1), ))
                            (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_use_dense_16368, _D_prev_16316, _active_16317, D, G, ) = kernel_a62fc1838dd04641b429d158b56622ea(_active_16317, __D_prev_16316_prev_16374, __active_16317_use_dense_16368, _D_prev_16316, D, G, __active_16317_alt_16364, finch_size(_active_16317, 0), finch_size(_active_16317, 1))
                        else
                            __active_16317_to_sparse_16369 = glam_release!(__active_16317_to_sparse_16369, glam_args)
                        end
                    else
                        __active_16317_in_dense_16367 = glam_release!(__active_16317_in_dense_16367, glam_args)
                        __active_16317_alt_16364 = glam_release!(__active_16317_alt_16364, glam_args)
                        __active_16317_alt_16364 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1), ))
                        (__D_prev_16316_prev_16374, __active_16317_alt_16364, _D_prev_16316, _active_16317, D, G, ) = kernel_5dc731be6aff4b349ec431396b643daa(_D_prev_16316, D, __D_prev_16316_prev_16374, _active_16317, G, __active_16317_alt_16364, finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1))
                        __active_16317_stored_16371 = glam_dimension_size(__active_16317_alt_16364, 1)
                        __active_16317_use_dense_16368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_use_dense_16368, _D_prev_16316, _active_16317, D, G, ) = kernel_e46833bb40d14650a11d9f77e692bd9d(__active_16317_stored_16371, __active_16317_alt_16364, __D_prev_16316_prev_16374, _D_prev_16316, _active_16317, D, G, __active_16317_use_dense_16368)
                        __active_16317_stored_16371 = glam_release!(__active_16317_stored_16371, glam_args)
                        if __active_16317_use_dense_16368[]
                            _active_16317 = glam_release!(_active_16317, glam_args)
                            _active_16317 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16317_alt_16364, 0), finch_size(__active_16317_alt_16364, 1), ))
                            (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_use_dense_16368, _D_prev_16316, _active_16317, D, G, ) = kernel_f4e4f32e142143c0a08f2acaae4e2b1f(__active_16317_alt_16364, __D_prev_16316_prev_16374, __active_16317_use_dense_16368, _D_prev_16316, D, G, _active_16317, finch_size(__active_16317_alt_16364, 0), finch_size(__active_16317_alt_16364, 1))
                        end
                    end
                    __active_16317_in_dense_16367 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_in_dense_16367, __active_16317_use_dense_16368, _D_prev_16316, _active_16317, D, G, ) = kernel_95985932f0534470bf38db862e5a28c4(__active_16317_use_dense_16368, __D_prev_16316_prev_16374, __active_16317_alt_16364, _D_prev_16316, _active_16317, D, G, __active_16317_in_dense_16367)
                    if __active_16317_use_dense_16368[]
                        __active_16317_use_dense_16368 = glam_release!(__active_16317_use_dense_16368, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_16317, 0), finch_size(G, 1), ))
                        (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_in_dense_16367, _D_prev_16316, _active_16317, D, D_new, G, ) = kernel_3bf0537412b144eabf237a208eeee5e2(_active_16317, D, _D_prev_16316, G, __D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_in_dense_16367, D_new, finch_size(_active_16317, 0), finch_size(_active_16317, 1), finch_size(G, 1))
                    else
                        __active_16317_use_dense_16368 = glam_release!(__active_16317_use_dense_16368, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16317_alt_16364, 0), finch_size(G, 1), ))
                        (__D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_in_dense_16367, _D_prev_16316, _active_16317, D, D_new, G, ) = kernel_5d89212f5ffc42ef9e5c093f15f0232f(__active_16317_alt_16364, D, _D_prev_16316, G, __D_prev_16316_prev_16374, __active_16317_in_dense_16367, _active_16317, D_new, finch_size(__active_16317_alt_16364, 0), finch_size(__active_16317_alt_16364, 1), finch_size(G, 1))
                    end
                    __D_prev_16316_changed_16377 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_16381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_16373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16317_alt_16364, __active_16317_in_dense_16367, _D_prev_16316, _active_16317, _changed_16373, D, G, ) = kernel_65211e0ce0954bb6bb96f616fb88aa3a(D, D_new, _D_prev_16316, __D_prev_16316_prev_16374, __active_16317_alt_16364, __active_16317_in_dense_16367, _active_16317, G, __D_prev_16316_changed_16377, _D_changed_16381, _changed_16373, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_16316, 0), finch_size(_D_prev_16316, 1))
                    __D_prev_16316_changed_16377 = glam_release!(__D_prev_16316_changed_16377, glam_args)
                    __D_prev_16316_prev_16374 = glam_release!(__D_prev_16316_prev_16374, glam_args)
                    _D_changed_16381 = glam_release!(_D_changed_16381, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_16373 = glam_release!(_changed_16373, glam_args)
                break
            end
            _changed_16382 = glam_release!(_changed_16382, glam_args)
            __active_16317_in_alt_16372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16317_in_alt_16372, D, ) = kernel_483f8c5620cc496899171618501e4216(__active_16317_in_dense_16367, D, __active_16317_in_alt_16372)
            __active_16317_alt_16364 = glam_release!(__active_16317_alt_16364, glam_args)
            __active_16317_in_dense_16367 = glam_release!(__active_16317_in_dense_16367, glam_args)
            _D_prev_16316 = glam_release!(_D_prev_16316, glam_args)
            _active_16317 = glam_release!(_active_16317, glam_args)
            if __active_16317_in_alt_16372[]
                __active_16317_in_alt_16372 = glam_release!(__active_16317_in_alt_16372, glam_args)
            else
                __active_16317_in_alt_16372 = glam_release!(__active_16317_in_alt_16372, glam_args)
            end
            break
        end
        _changed_16391 = glam_release!(_changed_16391, glam_args)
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
