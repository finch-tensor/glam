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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#18371 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18372, D, G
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
    Finch.@finch_kernel function kernel_ffee4736111f4859b29f664843a114cd(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#18346 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18370 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18370, #delta#18332, #start#18333, D, G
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
    Finch.@finch_kernel function kernel_e7cce3d35d904729a1586d84baed5f25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2[] := 2.0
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
# arguments: #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18347 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18348 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#18347, #condition#18356, #delta#18332, #start#18333, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e7a2f23cebd84daeae9d8acac6dd2f5e(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18347 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18350 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18334 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18349 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18334, #bucket#18347, #condition#18355, #delta#18332, #hi#18351, #lo#18350, #start#18333, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_b9a918c2c757491d9a2cf0bb7c45a154(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                v7[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17,v16] >= v5[]),(v3[v17,v16] < v6[])),v3[v17,v16],Inf)
            end
        end
        v8 .= 0
        for v18 = 1:v14
            for v19 = 1:v15
                v8[] += !isequal(v7[v19,v18],Inf)
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v7,v1,v9,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 4
# arguments: #D_bucket#18334 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18350 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#18347 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#18335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18352 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18349 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18334, #bucket#18347, #condition#18355, #delta#18332, #hi#18351, #lo#18350, #start#18333, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_c7189532d38c4c4e83e1101be6908557(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v17,v18,v19,v20,v21)
        v9 .= Inf
        for v22 = 1:v18
            for v23 = 1:v19
                if !isequal(v8[v23,v22],Inf)
                    for v24 = 1:v15
                        if !isequal((v8[v23,v22] + v1[v24,v23]),Inf)
                            v9[v24,v22] <<min>>= (v8[v23,v22] + v1[v24,v23])
                        end
                    end
                end
            end
        end
        for v25 = 1:v20
            for v26 = 1:v21
                v2[v26,v25] <<min>>= v9[v26,v25]
            end
        end
        v0 .= Inf
        for v27 = 1:v16
            for v28 = 1:v17
                v0[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v28,v27] >= v3[]),(v2[v28,v27] < v4[])),v2[v28,v27],Inf)
            end
        end
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += !isequal(v0[v30,v29],v8[v30,v29])
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v11,v6,v4,v3,v7,v2,v1
    end
end)

# block kernel 5
# arguments: #bucket#18347 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18348 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#18347, #condition#18356, #delta#18332, #start#18333, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_1a8e067888b74ebda8e5803b675e69b5(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v5 .= 0
        for v11 = 1:v7
            for v12 = 1:v8
                v5[] += Finch.and((v1[v12,v11] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v12,v11],Inf))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

# block kernel 6
# arguments: #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#18343 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18357 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18358 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18369 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#18343, #G_L#18340, #bucket#18357, #condition#18369, #delta#18332, #start#18333, D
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
    Finch.@finch_kernel function kernel_a37174cca1e843959c6a75fd73857707(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 7
# arguments: #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18357 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18343 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18334 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18359 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18334, #G_H#18343, #G_L#18340, #bucket#18357, #condition#18368, #delta#18332, #hi#18361, #lo#18360, #start#18333, D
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
    Finch.@finch_kernel function kernel_924e62e3687b45328be67b723855beb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 8
# arguments: #D_bucket#18334 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#18343 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18357 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#18335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18359 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18368 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18334, #G_H#18343, #G_L#18340, #bucket#18357, #condition#18368, #delta#18332, #hi#18361, #lo#18360, #start#18333, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d86ca26048b845ff8eb4d9e588674d7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v18,v21,v22,v23,v24)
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
        for v28 = 1:v23
            for v29 = 1:v24
                v2[v29,v28] <<min>>= v10[v29,v28]
            end
        end
        v0 .= Inf
        for v30 = 1:v17
            for v31 = 1:v18
                v0[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v31,v30] >= v3[]),(v2[v31,v30] < v4[])),v2[v31,v30],Inf)
            end
        end
        v11 .= 0
        for v32 = 1:v13
            for v33 = 1:v14
                v11[] += !isequal(v0[v33,v32],v9[v33,v32])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v0,v5,v1,v6,v12,v7,v4,v3,v8,v2
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#18343 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18357 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18333 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#18340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18334 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#18365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#18358 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18369 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#18343, #G_L#18340, #bucket#18357, #condition#18369, #delta#18332, #start#18333, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_14f907551b124bc4bfa2778823cd4e77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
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

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18373, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9e7e1ad51ffb45b5affe0f7db2f0326e(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18373, D, G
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
    Finch.@finch_kernel function kernel_07530e147410470ba30083375bff3419(v0,v1,v2,v3,v4,v5,v6,v8,v11,v12)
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
        for v20 = 1:v5
            for v21 = 1:v6
                v4[] |= !isequal(v0[v21,v20],v2[v21,v20])
            end
        end
        return v4,v0,v1
    end
end)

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
    local D, _ok_18371, _condition_18372, _delta_18332, _start_18333, _ok_18346, _condition_18370, _bucket_18347, _remaining_18348, _condition_18356, _lo_18350, _hi_18351, _D_bucket_18334, _count_18349, _condition_18355, _D_bucket_prev_18335, _D_reached_18352, _G_L_18340, _G_H_18343, _bucket_18357, _remaining_18358, _condition_18369, _lo_18360, _hi_18361, _count_18359, _condition_18368, _D_reached_18362, _D_reached_heavy_18365, _changed_18373, _D_prev_18374, D_new
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_18371 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_18372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_18372, D, G, ) = kernel_ffee4736111f4859b29f664843a114cd(S, G, D, _ok_18371, _condition_18372, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_18371 = glam_release!(_ok_18371, glam_args)
    if _condition_18372[]
        _condition_18372 = glam_release!(_condition_18372, glam_args)
        _delta_18332 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_18333 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_18346 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_18370 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_18370, _delta_18332, _start_18333, D, G, ) = kernel_e7cce3d35d904729a1586d84baed5f25(D, G, _delta_18332, _start_18333, _ok_18346, _condition_18370, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_18346 = glam_release!(_ok_18346, glam_args)
        if _condition_18370[]
            _condition_18370 = glam_release!(_condition_18370, glam_args)
            _bucket_18347 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18348 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_18347, _condition_18356, _delta_18332, _start_18333, D, G, ) = kernel_e7a2f23cebd84daeae9d8acac6dd2f5e(_delta_18332, _start_18333, D, G, _bucket_18347, _remaining_18348, _condition_18356)
            _remaining_18348 = glam_release!(_remaining_18348, glam_args)
            while _condition_18356[]
                _condition_18356 = glam_release!(_condition_18356, glam_args)
                _lo_18350 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_18334 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18349 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_18334, _bucket_18347, _condition_18355, _delta_18332, _hi_18351, _lo_18350, _start_18333, D, G, ) = kernel_b9a918c2c757491d9a2cf0bb7c45a154(_start_18333, _bucket_18347, _delta_18332, D, G, _lo_18350, _hi_18351, _D_bucket_18334, _count_18349, _condition_18355, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1))
                _count_18349 = glam_release!(_count_18349, glam_args)
                while _condition_18355[]
                    _condition_18355 = glam_release!(_condition_18355, glam_args)
                    _D_bucket_prev_18335 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), ))
                    _D_reached_18352 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), ))
                    _count_18349 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_18335, _D_bucket_18334 = _D_bucket_18334, _D_bucket_prev_18335
                    (_D_bucket_18334, _bucket_18347, _condition_18355, _delta_18332, _hi_18351, _lo_18350, _start_18333, D, G, ) = kernel_c7189532d38c4c4e83e1101be6908557(_D_bucket_18334, G, D, _lo_18350, _hi_18351, _bucket_18347, _delta_18332, _start_18333, _D_bucket_prev_18335, _D_reached_18352, _count_18349, _condition_18355, finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_18335, 0), finch_size(_D_bucket_prev_18335, 1), finch_size(_D_reached_18352, 0), finch_size(_D_reached_18352, 1))
                    _D_bucket_prev_18335 = glam_release!(_D_bucket_prev_18335, glam_args)
                    _D_reached_18352 = glam_release!(_D_reached_18352, glam_args)
                    _count_18349 = glam_release!(_count_18349, glam_args)
                end
                _condition_18355 = glam_release!(_condition_18355, glam_args)
                _remaining_18348 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_18347, _condition_18356, _delta_18332, _start_18333, D, G, ) = kernel_1a8e067888b74ebda8e5803b675e69b5(_bucket_18347, D, _start_18333, _delta_18332, G, _remaining_18348, _condition_18356, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_18334 = glam_release!(_D_bucket_18334, glam_args)
                _hi_18351 = glam_release!(_hi_18351, glam_args)
                _lo_18350 = glam_release!(_lo_18350, glam_args)
                _remaining_18348 = glam_release!(_remaining_18348, glam_args)
            end
            _condition_18356 = glam_release!(_condition_18356, glam_args)
            _bucket_18347 = glam_release!(_bucket_18347, glam_args)
            _delta_18332 = glam_release!(_delta_18332, glam_args)
            _start_18333 = glam_release!(_start_18333, glam_args)
        else
            _condition_18370 = glam_release!(_condition_18370, glam_args)
            _G_L_18340 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_18343 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_18357 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18358 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18369 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_18343, _G_L_18340, _bucket_18357, _condition_18369, _delta_18332, _start_18333, D, ) = kernel_a37174cca1e843959c6a75fd73857707(_delta_18332, G, _start_18333, D, _G_L_18340, _G_H_18343, _bucket_18357, _remaining_18358, _condition_18369, finch_size(G, 0), finch_size(G, 1))
            _remaining_18358 = glam_release!(_remaining_18358, glam_args)
            while _condition_18369[]
                _condition_18369 = glam_release!(_condition_18369, glam_args)
                _lo_18360 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18361 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_18334 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18359 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_18334, _G_H_18343, _G_L_18340, _bucket_18357, _condition_18368, _delta_18332, _hi_18361, _lo_18360, _start_18333, D, ) = kernel_924e62e3687b45328be67b723855beb3(_start_18333, _bucket_18357, _delta_18332, D, _G_H_18343, _G_L_18340, _lo_18360, _hi_18361, _D_bucket_18334, _count_18359, _condition_18368, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1))
                _count_18359 = glam_release!(_count_18359, glam_args)
                while _condition_18368[]
                    _condition_18368 = glam_release!(_condition_18368, glam_args)
                    _D_bucket_prev_18335 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), ))
                    _D_reached_18362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), ))
                    _count_18359 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18368 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_18335, _D_bucket_18334 = _D_bucket_18334, _D_bucket_prev_18335
                    (_D_bucket_18334, _G_H_18343, _G_L_18340, _bucket_18357, _condition_18368, _delta_18332, _hi_18361, _lo_18360, _start_18333, D, ) = kernel_d86ca26048b845ff8eb4d9e588674d7d(_D_bucket_18334, _G_L_18340, D, _lo_18360, _hi_18361, _G_H_18343, _bucket_18357, _delta_18332, _start_18333, _D_bucket_prev_18335, _D_reached_18362, _count_18359, _condition_18368, finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), finch_size(_G_L_18340, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_18335, 0), finch_size(_D_bucket_prev_18335, 1), finch_size(_D_reached_18362, 0), finch_size(_D_reached_18362, 1))
                    _D_bucket_prev_18335 = glam_release!(_D_bucket_prev_18335, glam_args)
                    _D_reached_18362 = glam_release!(_D_reached_18362, glam_args)
                    _count_18359 = glam_release!(_count_18359, glam_args)
                end
                _condition_18368 = glam_release!(_condition_18368, glam_args)
                _D_bucket_18334 = glam_release!(_D_bucket_18334, glam_args)
                _D_bucket_18334 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_18365 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_18358 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18369 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_18343, _G_L_18340, _bucket_18357, _condition_18369, _delta_18332, _start_18333, D, ) = kernel_14f907551b124bc4bfa2778823cd4e77(D, _lo_18360, _hi_18361, _G_H_18343, _bucket_18357, _start_18333, _delta_18332, _G_L_18340, _D_bucket_18334, _D_reached_heavy_18365, _remaining_18358, _condition_18369, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_18343, 1), finch_size(_D_bucket_18334, 0), finch_size(_D_bucket_18334, 1), finch_size(_D_reached_heavy_18365, 0), finch_size(_D_reached_heavy_18365, 1))
                _D_bucket_18334 = glam_release!(_D_bucket_18334, glam_args)
                _D_reached_heavy_18365 = glam_release!(_D_reached_heavy_18365, glam_args)
                _hi_18361 = glam_release!(_hi_18361, glam_args)
                _lo_18360 = glam_release!(_lo_18360, glam_args)
                _remaining_18358 = glam_release!(_remaining_18358, glam_args)
            end
            _condition_18369 = glam_release!(_condition_18369, glam_args)
            _G_H_18343 = glam_release!(_G_H_18343, glam_args)
            _G_L_18340 = glam_release!(_G_L_18340, glam_args)
            _bucket_18357 = glam_release!(_bucket_18357, glam_args)
            _delta_18332 = glam_release!(_delta_18332, glam_args)
            _start_18333 = glam_release!(_start_18333, glam_args)
        end
    else
        _condition_18372 = glam_release!(_condition_18372, glam_args)
        _changed_18373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_18373, D, G, ) = kernel_9e7e1ad51ffb45b5affe0f7db2f0326e(D, G, _changed_18373)
        while _changed_18373[]
            _changed_18373 = glam_release!(_changed_18373, glam_args)
            _D_prev_18374 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_18373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_18373, D, G, ) = kernel_07530e147410470ba30083375bff3419(D, G, _D_prev_18374, D_new, _changed_18373, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_prev_18374 = glam_release!(_D_prev_18374, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_18373 = glam_release!(_changed_18373, glam_args)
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
