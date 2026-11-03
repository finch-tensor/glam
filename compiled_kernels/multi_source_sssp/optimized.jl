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

# The transposes the caller provided for this call, each matrix keyed to its
# transpose and each transpose to its matrix. glam_call fills it around the
# driver.
const GLAM_TRANSPOSES = IdDict{Any, Any}()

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
    return nothing
end

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided. The driver binds the result, nothing, to
# the released alias, so releasing it again does nothing.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    haskey(GLAM_TRANSPOSES, tns) || glam_release!(tns)
    return nothing
end

glam_release!(::Nothing, ::Tuple) = nothing

# Transposes the GLAM backend runs outside of Finch kernels.

using SparseArrays

# The transpose of A: the one the caller provided, or else a fresh one.
function glam_transpose(A)
    haskey(GLAM_TRANSPOSES, A) && return GLAM_TRANSPOSES[A]
    return glam_compute_transpose(A)
end

# Transpose a Dense(SparseList) matrix with SparseArrays: view it as a
# SparseMatrixCSC, transpose that, which SparseArrays does with halfperm!,
# and view the result as a Dense(SparseList) matrix again. The ptr and idx
# vectors are 0-based in a PlusOneVector, as the kernels take them, and
# 1-based in a SparseMatrixCSC, so they are shifted on the way in and out.
function glam_compute_transpose(A)
    sparse_lvl = A.lvl.lvl
    n = A.lvl.shape
    m = sparse_lvl.shape
    S = SparseMatrixCSC(
        m, n, sparse_lvl.ptr.data .+ 1, sparse_lvl.idx.data .+ 1, sparse_lvl.lvl.val
    )
    T = copy(transpose(S))
    lvl = Finch.ElementLevel(Finch.fill_value(A), T.nzval)
    lvl = Finch.SparseListLevel(
        lvl, n, Finch.PlusOneVector(T.colptr .- 1), Finch.PlusOneVector(T.rowval .- 1)
    )
    return Finch.Tensor(Finch.DenseLevel(lvl, m))
end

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#2358 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2359 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2359, D, G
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
    Finch.@finch_kernel function kernel_074da26e15734fcfb35ffb541d2d0841(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#2351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2352 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2340 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2348, #G_L#2345, #bucket#2339, #condition#2357, #delta#2337, #start#2338, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b3fd90badcde40a0b2306e276e29ad45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v2 .= 0.0
        for v19 = 1:v11
            for v20 = 1:v12
                v2[] += ifelse(!isequal(v0[v20,v19],Inf),abs(v0[v20,v19]),0.0)
            end
        end
        v3 .= 0
        for v21 = 1:v11
            for v22 = 1:v12
                v3[] += !isequal(v0[v22,v21],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                if !isequal(ifelse(!((v4[] <= v0[v24,v23])),v0[v24,v23],Inf),Inf)
                    v5[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!((v4[] <= v0[v24,v23])),v0[v24,v23],Inf)
                end
            end
        end
        v6 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(ifelse((v4[] <= v0[v26,v25]),v0[v26,v25],Inf),Inf)
                    v6[v26,v25] <<Finch.initwrite(Inf)>>= ifelse((v4[] <= v0[v26,v25]),v0[v26,v25],Inf)
                end
            end
        end
        v7 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v7[] <<min>>= v1[v28,v27]
            end
        end
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= 0
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= 1
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v6,v5,v8,v10,v4,v7,v1
    end
end)

# block kernel 2
# arguments: #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2413 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2414 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #init_arg#2413, #init_arg#2414, #lo#2343, #start#2338, D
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
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_9b93af2693fc4237b07120ed28a78ef7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                v8[v20,v19] <<Finch.initwrite(Inf)>>= v3[v20,v19]
            end
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,1)
        return v8,v4,v5,v1,v2,v7,v9,v10,v6,v0,v3
    end
end)

# block kernel 3
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #changed#2411, #delta#2337, #hi#2344, #lo#2343, #start#2338, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_350d344a25634bd0bd80a44eddc21d57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 4
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#2342_prev#2360, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
        v16 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_a8e35436294945a8b5f150bb267bd3cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14,v16,v19,v20,v21,v22)
        v9 .= Inf
        for v23 = 1:v13
            for v24 = 1:v14
                v9[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v1[v24,v23] >= v2[]),(v1[v24,v23] < v3[])),v1[v24,v23],Inf)
            end
        end
        v10 .= Inf
        for v25 = 1:v19
            for v26 = 1:v20
                if !isequal(v9[v26,v25],Inf)
                    for v27 = 1:v16
                        v10[v27,v25] <<min>>= (v9[v26,v25] + v4[v27,v26])
                    end
                end
            end
        end
        for v28 = 1:v21
            for v29 = 1:v22
                v0[v29,v28] <<min>>= v10[v29,v28]
            end
        end
        return v9,v0,v5,v4,v6,v7,v3,v2,v8,v1,v10
    end
end)

# block kernel 5
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2409 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2410 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#2342_prev#2360, ##G_L#2345_T#2385, ##G_L#2345_stored#2386, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #init_arg#2409, #init_arg#2410, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_88b4a10986284f16a640131156ebf6a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v13,v14,v9,v10,v11,v12
    end
end)

# block kernel 6
# arguments: ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2360, ##G_L#2345_T#2385, ##G_L#2345_stored#2386, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #changed#2407, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f4253d963a034b6c8e800824d67088ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2408 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2361 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2387 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2389 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#2341_prev#2408, ##D_masked#2342_prev#2360, ##G_L#2345_T#2385, ##G_L#2345_stored#2386, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #active#2361, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #push_pull_condition#2389, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_9ebf1ad9fa2348df960db6561c1ce590(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
        v13 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v13[v40,v39] <<Finch.initwrite(Inf)>>= v0[v40,v39]
            end
        end
        v14 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                v14[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v42,v41] >= v1[]),(v0[v42,v41] < v2[])),v0[v42,v41],Inf)
            end
        end
        v15 .= Inf
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(ifelse(!isequal(v3[v44,v43],v14[v44,v43]),0,Inf),Inf)
                    v15[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v44,v43],v14[v44,v43]),0,Inf)
                end
            end
        end
        for v45 = 1:v37
            for v46 = 1:v38
                if !isequal(v15[v46,v45],Inf)
                    v3[v46,v45] := v14[v46,v45]
                end
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= (finch_size(v15,0) * finch_size(v4,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((finch_size(v15,0) * min(finch_size(v15,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v15,1),finch_size(v5,0)),1)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v13,v3,v4,v6,v0,v14,v7,v5,v15,v8,v9,v2,v1,v18,v10,v11,v12
    end
end)

# block kernel 8
# arguments: #active#2361 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2408 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2376 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2805 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#2341_prev#2408, ##D_masked#2342_prev#2360, ##G_L#2345_T#2385, ##G_L#2345_stored#2386, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #active_result#2376, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_bad25c357b444e719d073e4575c74d10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= Inf
        for v40 = 1:v18
            for v41 = 1:v20
                v17 .= Inf
                for v42 = 1:v19
                    v17[] <<min>>= (v0[Finch.follow(v42),v40] + v1[v42,v41])
                end
                if !isequal(v17[],Inf)
                    v16[v41,v40] <<min>>= v17[]
                end
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 9
# arguments: #active#2361 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2408 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2376 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#2341_prev#2408, ##D_masked#2342_prev#2360, ##G_L#2345_T#2385, ##G_L#2345_stored#2386, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #active_result#2376, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_77896f8fec8e48888ab981693a3720ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v20
                        if !isequal((v0[v40,v39] + v1[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v1[v41,v40])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 10
# arguments: #active_result#2376 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2408 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2386 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2360, ##G_L#2345_T#2385, ##G_L#2345_stored#2386, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #changed#2407, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v27 = 1
        v28 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_ba3fb4476b6e4a63927c8796f14cfad7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v27,v28,v41,v42)
        v16 .= Inf
        for v43 = 1:v19
            for v44 = 1:v22
                if !isequal(v1[v44,v43],Inf)
                    for v45 = 1:v20
                        v16[v45,v43] <<min>>= (ifelse(!isequal(v0[Finch.follow(v45),v43],Inf),0,Inf) + v1[v44,v43] + v2[v45,v44])
                    end
                end
            end
        end
        v17 .= Inf
        for v46 = 1:v19
            for v47 = 1:v20
                v17[v47,v46] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v47,v46],Inf),v16[v47,v46],v3[v47,v46])
            end
        end
        for v48 = 1:v41
            for v49 = 1:v42
                v4[v49,v48] <<min>>= v17[v49,v48]
            end
        end
        v18 .= false
        for v50 = 1:v27
            for v51 = 1:v28
                v18[] |= !isequal(v4[v51,v50],v5[v51,v50])
            end
        end
        return v6,v7,v8,v4,v9,v2,v10,v18,v11,v12,v13,v14,v15,v17
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#2340 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2362, #G_H#2348, #G_L#2345, #bucket#2339, #condition#2357, #delta#2337, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v18 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_370f3ed2dd984e2f86847a40e2e3cf0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v21,v22,v23,v24)
        for v25 = 1:v15
            for v26 = 1:v16
                v0[v26,v25] <<min>>= v1[v26,v25]
            end
        end
        v9 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v9[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v28,v27] >= v2[]),(v0[v28,v27] < v3[])),v0[v28,v27],Inf)
            end
        end
        v10 .= Inf
        for v29 = 1:v21
            for v30 = 1:v22
                if !isequal(v9[v30,v29],Inf)
                    for v31 = 1:v18
                        v10[v31,v29] <<min>>= (v9[v30,v29] + v4[v31,v30])
                    end
                end
            end
        end
        for v32 = 1:v23
            for v33 = 1:v24
                v0[v33,v32] <<min>>= v10[v33,v32]
            end
        end
        v5[] += 1
        v11 .= 0
        for v34 = 1:v13
            for v35 = 1:v14
                v11[] += Finch.and((v0[v35,v34] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v35,v34],Inf))
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v4,v8,v5,v12,v7,v6,v0,v10
    end
end)

# block kernel 12
# arguments: #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2421 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2422 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #init_arg#2421, #init_arg#2422, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e76c97b992654d408f96c40db133dda1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                v14[v34,v33] <<Finch.initwrite(Inf)>>= v3[v34,v33]
            end
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v14,0)
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v14,1)
        return v4,v5,v6,v7,v8,v14,v9,v10,v1,v2,v13,v15,v16,v12,v0,v3,v11
    end
end)

# block kernel 13
# arguments: ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #changed#2419, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2b03f9b1c1a548ef94bc47375de6168c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2392 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2394 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_condition#2395 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#2396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #push_pull_condition#2395, #push_pull_condition#2396, #start#2338, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_e6e2e2bb2bae48e7881d0682a7ef6acd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v23,v24,v35,v36)
        v14 .= Inf
        for v39 = 1:v23
            for v40 = 1:v24
                v14[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v1[v40,v39] >= v2[]),(v1[v40,v39] < v3[])),v1[v40,v39],Inf)
            end
        end
        v15 .= Inf
        for v41 = 1:v35
            for v42 = 1:v36
                v15[v42,v41] <<Finch.initwrite(Inf)>>= v14[v42,v41]
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= (finch_size(v14,0) * finch_size(v4,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((finch_size(v14,0) * min(finch_size(v14,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v14,1),finch_size(v5,0)),1)))
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= (finch_size(v4,0) * finch_size(v14,0))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= Finch.and((v16[] <= v17[]),(v16[] <= v18[]))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= Finch.and((v17[] < v16[]),(v17[] <= v18[]))
        return v15,v7,v8,v9,v4,v6,v0,v14,v10,v5,v11,v12,v3,v2,v19,v20,v13,v1
    end
end)

# block kernel 15
# arguments: #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3229 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2ae5268c8895476db245341f9bb1ef9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= Inf
        for v38 = 1:v18
            for v39 = 1:v20
                v17 .= Inf
                for v40 = 1:v19
                    v17[] <<min>>= (v0[v40,v38] + v1[v40,v39])
                end
                v16[v39,v38] <<min>>= v17[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 16
# arguments: #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_1f1073a1198a49b4b38255cc39d219a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    for v39 = 1:v20
                        v16[v39,v37] <<min>>= (v0[v38,v37] + v1[v39,v38])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 17
# arguments: #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3402 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
# reuses kernel_2ae5268c8895476db245341f9bb1ef9b

# block kernel 18
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2417 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2418 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #delta#2337, #hi#2344, #init_arg#2417, #init_arg#2418, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_2c7be819687b4c0e8324f9d148a20d45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v21)
        for v36 = 1:v20
            for v37 = 1:v21
                v0[v37,v36] <<min>>= v1[v37,v36]
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v16,v17,v13,v14,v15,v1
    end
end)

# block kernel 19
# arguments: ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #changed#2415, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aca1990b534e4a4b9687805c1d277b1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 20
# arguments: #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2416 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2361 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2399 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#2341_prev#2416, ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #active#2361, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #push_pull_condition#2401, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v44 = 1
        v45 = 1
    Finch.@finch_kernel function kernel_35f0c70d27dc4b6196cbdc8e7b6f97ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v44,v45)
        v16 .= Inf
        for v46 = 1:v22
            for v47 = 1:v23
                v16[v47,v46] <<Finch.initwrite(Inf)>>= v0[v47,v46]
            end
        end
        v17 .= Inf
        for v48 = 1:v22
            for v49 = 1:v23
                v17[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf)
            end
        end
        v18 .= Inf
        for v50 = 1:v24
            for v51 = 1:v25
                if !isequal(ifelse(!isequal(v3[v51,v50],v17[v51,v50]),0,Inf),Inf)
                    v18[v51,v50] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v51,v50],v17[v51,v50]),0,Inf)
                end
            end
        end
        for v52 = 1:v44
            for v53 = 1:v45
                if !isequal(v18[v53,v52],Inf)
                    v3[v53,v52] := v17[v53,v52]
                end
            end
        end
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (finch_size(v18,0) * finch_size(v4,0))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= ((finch_size(v18,0) * min(finch_size(v18,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v18,1),finch_size(v5,0)),1)))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v16,v3,v7,v8,v9,v4,v6,v0,v17,v10,v5,v18,v11,v12,v2,v1,v21,v13,v14,v15
    end
end)

# block kernel 21
# arguments: #active#2361 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2416 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2368 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3590 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#2341_prev#2416, ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #active_result#2368, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_575c4888741a44c3aab47ae8513fbfb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= Inf
        for v47 = 1:v21
            for v48 = 1:v23
                v20 .= Inf
                for v49 = 1:v22
                    v20[] <<min>>= (v0[Finch.follow(v49),v47] + v1[v49,v48])
                end
                if !isequal(v20[],Inf)
                    v19[v48,v47] <<min>>= v20[]
                end
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v19,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 22
# arguments: #active#2361 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2416 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2368 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#2341_prev#2416, ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #D_masked#2342, #G_H#2348, #G_L#2345, #active_result#2368, #bucket#2339, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_a4799c358c2b446181cc6bae801ba0d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= Inf
        for v46 = 1:v20
            for v47 = 1:v21
                if !isequal(v0[v47,v46],Inf)
                    for v48 = 1:v23
                        if !isequal((v0[v47,v46] + v1[v48,v47]),Inf)
                            v19[v48,v46] <<min>>= (v0[v47,v46] + v1[v48,v47])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v19,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 23
# arguments: #active_result#2368 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#2341_prev#2416 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2360 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2360, ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_bucket#2341, #G_H#2348, #G_L#2345, #bucket#2339, #changed#2415, #delta#2337, #hi#2344, #lo#2343, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v23 = 1
        v25 = 1
        v30 = 1
        v31 = 1
        v48 = 1
        v49 = 1
    Finch.@finch_kernel function kernel_59cde17ccba3466aa4990d676dd15162(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v30,v31,v48,v49)
        v19 .= Inf
        for v50 = 1:v22
            for v51 = 1:v25
                if !isequal(v1[v51,v50],Inf)
                    for v52 = 1:v23
                        v19[v52,v50] <<min>>= (ifelse(!isequal(v0[Finch.follow(v52),v50],Inf),0,Inf) + v1[v51,v50] + v2[v52,v51])
                    end
                end
            end
        end
        v20 .= Inf
        for v53 = 1:v22
            for v54 = 1:v23
                v20[v54,v53] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v54,v53],Inf),v19[v54,v53],v3[v54,v53])
            end
        end
        for v55 = 1:v48
            for v56 = 1:v49
                v4[v56,v55] <<min>>= v20[v56,v55]
            end
        end
        v21 .= false
        for v57 = 1:v30
            for v58 = 1:v31
                v21[] |= !isequal(v4[v58,v57],v5[v58,v57])
            end
        end
        return v6,v7,v8,v9,v10,v11,v4,v12,v2,v13,v21,v14,v15,v16,v17,v18,v20
    end
end)

# block kernel 24
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#2341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2343 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2363 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2404 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2405 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_masked#2342, #G_H#2348, #G_L#2345, #active#2363, #bucket#2339, #delta#2337, #push_pull_condition#2406, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_1a816fffc9ed4546b27b0ec6d1d400ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v38,v39)
        for v40 = 1:v22
            for v41 = 1:v23
                v0[v41,v40] <<min>>= v1[v41,v40]
            end
        end
        v15 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                v15[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v43,v42] >= v2[]),(v0[v43,v42] < v3[])),v0[v43,v42],Inf)
            end
        end
        v16 .= Inf
        for v44 = 1:v24
            for v45 = 1:v25
                if !isequal(ifelse(!isequal(v4[v45,v44],v15[v45,v44]),0,Inf),Inf)
                    v16[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v4[v45,v44],v15[v45,v44]),0,Inf)
                end
            end
        end
        for v46 = 1:v38
            for v47 = 1:v39
                if !isequal(v16[v47,v46],Inf)
                    v4[v47,v46] := v15[v47,v46]
                end
            end
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= (finch_size(v16,0) * finch_size(v5,0))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((finch_size(v16,0) * min(finch_size(v16,1),finch_size(v6,0))) * (v7[] / max(min(finch_size(v16,1),finch_size(v6,0)),1)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v4,v5,v7,v8,v9,v15,v6,v10,v16,v11,v12,v19,v13,v0,v14
    end
end)

# block kernel 25
# arguments: #active#2363 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2373 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3812 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_masked#2342, #G_H#2348, #G_L#2345, #active_result#2373, #bucket#2339, #delta#2337, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0cee78988d1342ec9b32ff4ae1860cba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= Inf
        for v36 = 1:v16
            for v37 = 1:v18
                v15 .= Inf
                for v38 = 1:v17
                    v15[] <<min>>= (v0[Finch.follow(v38),v36] + v1[v38,v37])
                end
                if !isequal(v15[],Inf)
                    v14[v37,v36] <<min>>= v15[]
                end
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v14,v9,v10,v11,v12,v13
    end
end)

# block kernel 26
# arguments: #active#2363 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2373 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #D_masked#2342, #G_H#2348, #G_L#2345, #active_result#2373, #bucket#2339, #delta#2337, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_4bdd7b9707aa4c33a7a66199e0cd2692(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v35 = 1:v15
            for v36 = 1:v16
                if !isequal(v0[v36,v35],Inf)
                    for v37 = 1:v18
                        if !isequal((v0[v36,v35] + v1[v37,v36]),Inf)
                            v14[v37,v35] <<min>>= (v0[v36,v35] + v1[v37,v36])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v14,v9,v10,v11,v12,v13
    end
end)

# block kernel 27
# arguments: #active_result#2373 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#2342 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2348 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#2339 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2338 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2337 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#2342_prev#2362 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_T#2402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2348_stored#2403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2345_T#2390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2345_stored#2391 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2345 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2371 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2372 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#2340 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#2342_prev#2362, ##G_H#2348_T#2402, ##G_H#2348_stored#2403, ##G_L#2345_T#2390, ##G_L#2345_stored#2391, #G_H#2348, #G_L#2345, #bucket#2339, #condition#2357, #delta#2337, #start#2338, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_5032d2fe429e44d7b419ab4e0f68b3b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27,v38,v39)
        v14 .= Inf
        for v40 = 1:v18
            for v41 = 1:v21
                if !isequal(v1[v41,v40],Inf)
                    for v42 = 1:v19
                        v14[v42,v40] <<min>>= (ifelse(!isequal(v0[Finch.follow(v42),v40],Inf),0,Inf) + v1[v41,v40] + v2[v42,v41])
                    end
                end
            end
        end
        v15 .= Inf
        for v43 = 1:v18
            for v44 = 1:v19
                v15[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v44,v43],Inf),v14[v44,v43],v3[v44,v43])
            end
        end
        for v45 = 1:v38
            for v46 = 1:v39
                v4[v46,v45] <<min>>= v15[v46,v45]
            end
        end
        v5[] += 1
        v16 .= 0
        for v47 = 1:v26
            for v48 = 1:v27
                v16[] += Finch.and((v4[v48,v47] >= (v6[] + (v5[] * v7[]))),!isequal(v4[v48,v47],Inf))
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v8,v9,v10,v11,v12,v2,v13,v5,v17,v7,v6,v4,v15
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2429 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2430 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2429, #init_arg#2430, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d34b6ace7cb744b5a712b520f999e1af(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2427 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2427, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fe444bd9c3af4e1eb09ea5080e0ee179(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2425 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2426 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2364, #init_arg#2425, #init_arg#2426, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
        v9 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9aafc628c46540db9512fe2599b8eea2(v0,v1,v2,v3,v4,v5,v6,v7,v9,v12,v13)
        v2 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v2[v15,v14] <<Finch.initwrite(Inf)>>= v0[v15,v14]
            end
        end
        v3 .= Inf
        for v16 = 1:v6
            for v17 = 1:v7
                if !isequal(v0[v17,v16],Inf)
                    for v18 = 1:v9
                        v3[v18,v16] <<min>>= (v0[v17,v16] + v1[v18,v17])
                    end
                end
            end
        end
        for v19 = 1:v12
            for v20 = 1:v13
                v0[v20,v19] <<min>>= v3[v20,v19]
            end
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v4,v5,v0,v3,v1
    end
end)

# block kernel 31
# arguments: #D_prev#2364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2364, #changed#2423, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2594c64f2684b7c9818508cb0dc4adc(v0,v1,v2,v3,v4)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v2,v3
    end
end)

# block kernel 32
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2365 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2364, #changed#2423, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v19 = 1
        v20 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_f22e9fff49194fceae6ba5b1eb9ead76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v19,v20,v23,v24)
        v4 .= Inf
        for v25 = 1:v9
            for v26 = 1:v10
                v4[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        v5 .= Inf
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(ifelse(!isequal(v1[v28,v27],v0[v28,v27]),0,Inf),Inf)
                    v5[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v28,v27],v0[v28,v27]),0,Inf)
                end
            end
        end
        for v29 = 1:v19
            for v30 = 1:v20
                if !isequal(v5[v30,v29],Inf)
                    v1[v30,v29] := v0[v30,v29]
                end
            end
        end
        v6 .= Inf
        for v31 = 1:v19
            for v32 = 1:v20
                if !isequal(v5[v32,v31],Inf)
                    if !isequal(v0[v32,v31],Inf)
                        for v33 = 1:v14
                            v6[v33,v31] <<min>>= (ifelse(!isequal(v5[v32,v31],Inf),0,Inf) + v0[v32,v31] + v2[v33,v32])
                        end
                    end
                end
            end
        end
        v7 .= Inf
        for v34 = 1:v15
            for v35 = 1:v16
                v7[v35,v34] <<Finch.initwrite(Inf)>>= min(v3[v35,v34],v6[v35,v34])
            end
        end
        for v36 = 1:v23
            for v37 = 1:v24
                v0[v37,v36] <<min>>= v7[v37,v36]
            end
        end
        v8 .= false
        for v38 = 1:v9
            for v39 = 1:v10
                v8[] |= !isequal(v0[v39,v38],v4[v39,v38])
            end
        end
        return v1,v8,v0,v7,v2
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
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7()))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_2358, _condition_2359, _total_2351, _count_2352, _delta_2337, _G_L_2345, _G_H_2348, _start_2338, _bucket_2339, _remaining_2340, _condition_2357, _lo_2343, _hi_2344, _D_bucket_2341, _init_arg_2413, _init_arg_2414, _changed_2411, _D_masked_2342, D_new, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _init_arg_2409, _init_arg_2410, _changed_2407, __D_bucket_2341_prev_2408, _active_2361, _push_pull_cost_2387, _push_pull_cost_2388, _push_pull_condition_2389, _active_result_2376, _short_circuit_2805, _D_new_new_2374, _D_new_merged_2375, __D_masked_2342_prev_2362, __G_L_2345_T_2390, __G_L_2345_stored_2391, __G_H_2348_T_2402, __G_H_2348_stored_2403, _init_arg_2421, _init_arg_2422, _changed_2419, _push_pull_cost_2392, _push_pull_cost_2393, _push_pull_cost_2394, _push_pull_condition_2395, _push_pull_condition_2396, _short_circuit_3229, _short_circuit_3402, _init_arg_2417, _init_arg_2418, _changed_2415, __D_bucket_2341_prev_2416, _push_pull_cost_2399, _push_pull_cost_2400, _push_pull_condition_2401, _active_result_2368, _short_circuit_3590, _D_new_new_2366, _D_new_merged_2367, _active_2363, _push_pull_cost_2404, _push_pull_cost_2405, _push_pull_condition_2406, _active_result_2373, _short_circuit_3812, _D_new_new_2371, _D_new_merged_2372, _init_arg_2429, _init_arg_2430, _changed_2427, _D_prev_2364, _init_arg_2425, _init_arg_2426, _changed_2423, _D_prev_2424, _active_2365, _D_new_new_2381, _D_new_merged_2382
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_2358 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2359 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2359, D, G, ) = kernel_074da26e15734fcfb35ffb541d2d0841(S, G, D, _ok_2358, _condition_2359, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_2358 = glam_release!(_ok_2358, glam_args)
    if _condition_2359[]
        _condition_2359 = glam_release!(_condition_2359, glam_args)
        _total_2351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2352 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_2337 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_L_2345 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        _G_H_2348 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        _start_2338 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
        _bucket_2339 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _remaining_2340 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _condition_2357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_G_H_2348, _G_L_2345, _bucket_2339, _condition_2357, _delta_2337, _start_2338, D, ) = kernel_b3fd90badcde40a0b2306e276e29ad45(G, D, _total_2351, _count_2352, _delta_2337, _G_L_2345, _G_H_2348, _start_2338, _bucket_2339, _remaining_2340, _condition_2357, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_2352 = glam_release!(_count_2352, glam_args)
        _remaining_2340 = glam_release!(_remaining_2340, glam_args)
        _total_2351 = glam_release!(_total_2351, glam_args)
        while _condition_2357[]
            _condition_2357 = glam_release!(_condition_2357, glam_args)
            _lo_2343 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _hi_2344 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _D_bucket_2341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_2413 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_2414 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _init_arg_2413, _init_arg_2414, _lo_2343, _start_2338, D, ) = kernel_9b93af2693fc4237b07120ed28a78ef7(_start_2338, _bucket_2339, _delta_2337, D, _G_H_2348, _G_L_2345, _lo_2343, _hi_2344, _D_bucket_2341, _init_arg_2413, _init_arg_2414, finch_size(D, 0), finch_size(D, 1))
            _init_arg_2413 = glam_release!(_init_arg_2413, glam_args)
            _init_arg_2414 = glam_release!(_init_arg_2414, glam_args)
            _changed_2411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _changed_2411, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, ) = kernel_350d344a25634bd0bd80a44eddc21d57(_D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, _changed_2411)
            while _changed_2411[]
                _changed_2411 = glam_release!(_changed_2411, glam_args)
                _D_masked_2342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_2341, 0), finch_size(D, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                (__D_masked_2342_prev_2360, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_a8e35436294945a8b5f150bb267bd3cd(_D_bucket_2341, D, _lo_2343, _hi_2344, _G_L_2345, _G_H_2348, _bucket_2339, _delta_2337, _start_2338, _D_masked_2342, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(_G_L_2345, 1), finch_size(_D_masked_2342, 0), finch_size(_D_masked_2342, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                __G_L_2345_T_2385 = glam_transpose(_G_L_2345)
                __G_L_2345_stored_2386 = glam_stored(_G_L_2345)
                _init_arg_2409 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_2410 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (__D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _init_arg_2409, _init_arg_2410, _lo_2343, _start_2338, D, D_new, ) = kernel_88b4a10986284f16a640131156ebf6a1(_D_bucket_2341, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _init_arg_2409, _init_arg_2410)
                _init_arg_2409 = glam_release!(_init_arg_2409, glam_args)
                _init_arg_2410 = glam_release!(_init_arg_2410, glam_args)
                _changed_2407 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _changed_2407, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_f4253d963a034b6c8e800824d67088ae(__D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _changed_2407)
                while _changed_2407[]
                    _changed_2407 = glam_release!(_changed_2407, glam_args)
                    __D_bucket_2341_prev_2408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                    _D_masked_2342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                    _active_2361 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                    _push_pull_cost_2387 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_2388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2389 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_2341_prev_2408, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _active_2361, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _push_pull_condition_2389, _start_2338, D, D_new, ) = kernel_9ebf1ad9fa2348df960db6561c1ce590(_D_bucket_2341, _lo_2343, _hi_2344, __D_masked_2342_prev_2360, __G_L_2345_T_2385, _G_L_2345, __G_L_2345_stored_2386, _G_H_2348, _bucket_2339, _delta_2337, _start_2338, D, D_new, __D_bucket_2341_prev_2408, _D_masked_2342, _active_2361, _push_pull_cost_2387, _push_pull_cost_2388, _push_pull_condition_2389, finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), finch_size(__D_masked_2342_prev_2360, 0), finch_size(__D_masked_2342_prev_2360, 1), finch_size(_active_2361, 0), finch_size(_active_2361, 1))
                    _push_pull_cost_2387 = glam_release!(_push_pull_cost_2387, glam_args)
                    _push_pull_cost_2388 = glam_release!(_push_pull_cost_2388, glam_args)
                    if _push_pull_condition_2389[]
                        _push_pull_condition_2389 = glam_release!(_push_pull_condition_2389, glam_args)
                        _active_result_2376 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2361, 0), finch_size(__G_L_2345_T_2385, 0), ))
                        _short_circuit_2805 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_bucket_2341_prev_2408, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _active_result_2376, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_bad25c357b444e719d073e4575c74d10(_active_2361, __G_L_2345_T_2385, __D_bucket_2341_prev_2408, __D_masked_2342_prev_2360, __G_L_2345_stored_2386, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _active_result_2376, _short_circuit_2805, finch_size(_active_2361, 0), finch_size(_active_2361, 1), finch_size(__G_L_2345_T_2385, 0))
                        _active_2361 = glam_release!(_active_2361, glam_args)
                        _short_circuit_2805 = glam_release!(_short_circuit_2805, glam_args)
                    else
                        _push_pull_condition_2389 = glam_release!(_push_pull_condition_2389, glam_args)
                        _active_result_2376 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2361, 0), finch_size(_G_L_2345, 1), ))
                        (__D_bucket_2341_prev_2408, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _active_result_2376, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_77896f8fec8e48888ab981693a3720ae(_active_2361, _G_L_2345, __D_bucket_2341_prev_2408, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _D_masked_2342, _G_H_2348, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _active_result_2376, finch_size(_active_2361, 0), finch_size(_active_2361, 1), finch_size(_G_L_2345, 1))
                        _active_2361 = glam_release!(_active_2361, glam_args)
                    end
                    _D_new_new_2374 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_2376, 0), finch_size(_active_result_2376, 1), ))
                    _D_new_merged_2375 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_2376, 0), finch_size(_active_result_2376, 1), ))
                    _changed_2407 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(D_new, glam_args)
                    (__D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _changed_2407, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_ba3fb4476b6e4a63927c8796f14cfad7(_active_result_2376, _D_masked_2342, _G_L_2345, D_new, _D_bucket_2341, __D_bucket_2341_prev_2408, __D_masked_2342_prev_2360, __G_L_2345_T_2385, __G_L_2345_stored_2386, _G_H_2348, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, _D_new_new_2374, _D_new_merged_2375, _changed_2407, finch_size(_active_result_2376, 0), finch_size(_active_result_2376, 1), finch_size(_D_masked_2342, 1), finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), finch_size(_D_new_merged_2375, 0), finch_size(_D_new_merged_2375, 1))
                    __D_bucket_2341_prev_2408 = glam_release!(__D_bucket_2341_prev_2408, glam_args)
                    _D_masked_2342 = glam_release!(_D_masked_2342, glam_args)
                    _D_new_new_2374 = glam_release!(_D_new_new_2374, glam_args)
                    _active_result_2376 = glam_release!(_active_result_2376, glam_args)
                end
                _changed_2407 = glam_release!(_changed_2407, glam_args)
                break
            end
            _changed_2411 = glam_release!(_changed_2411, glam_args)
            _D_masked_2342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _remaining_2340 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_masked_2342_prev_2362, _G_H_2348, _G_L_2345, _bucket_2339, _condition_2357, _delta_2337, _start_2338, D, D_new, ) = kernel_370f3ed2dd984e2f86847a40e2e3cf0d(D, _D_bucket_2341, _lo_2343, _hi_2344, _G_H_2348, _bucket_2339, _start_2338, _delta_2337, _G_L_2345, _D_masked_2342, D_new, _remaining_2340, _condition_2357, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), finch_size(_G_H_2348, 1), finch_size(_D_masked_2342, 0), finch_size(_D_masked_2342, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_bucket_2341 = glam_release!(_D_bucket_2341, glam_args)
            _hi_2344 = glam_release!(_hi_2344, glam_args)
            _lo_2343 = glam_release!(_lo_2343, glam_args)
            _remaining_2340 = glam_release!(_remaining_2340, glam_args)
            __G_L_2345_T_2390 = glam_transpose(_G_L_2345)
            __G_L_2345_stored_2391 = glam_stored(_G_L_2345)
            __G_H_2348_T_2402 = glam_transpose(_G_H_2348)
            __G_H_2348_stored_2403 = glam_stored(_G_H_2348)
            while _condition_2357[]
                _condition_2357 = glam_release!(_condition_2357, glam_args)
                _lo_2343 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2344 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_2341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_2421 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_2422 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _init_arg_2421, _init_arg_2422, _lo_2343, _start_2338, D, D_new, ) = kernel_e76c97b992654d408f96c40db133dda1(_start_2338, _bucket_2339, _delta_2337, D, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _G_H_2348, _G_L_2345, D_new, _lo_2343, _hi_2344, _D_bucket_2341, _init_arg_2421, _init_arg_2422, finch_size(D, 0), finch_size(D, 1))
                _init_arg_2421 = glam_release!(_init_arg_2421, glam_args)
                _init_arg_2422 = glam_release!(_init_arg_2422, glam_args)
                _changed_2419 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _changed_2419, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_2b03f9b1c1a548ef94bc47375de6168c(__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _changed_2419)
                while _changed_2419[]
                    _changed_2419 = glam_release!(_changed_2419, glam_args)
                    _D_masked_2342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_masked_2342_prev_2360 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _push_pull_cost_2392 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_2393 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2394 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_2395 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_2396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _push_pull_condition_2395, _push_pull_condition_2396, _start_2338, D, ) = kernel_e6e2e2bb2bae48e7881d0682a7ef6acd(_D_bucket_2341, D, _lo_2343, _hi_2344, __G_L_2345_T_2390, _G_L_2345, __G_L_2345_stored_2391, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, _G_H_2348, _bucket_2339, _delta_2337, _start_2338, _D_masked_2342, __D_masked_2342_prev_2360, _push_pull_cost_2392, _push_pull_cost_2393, _push_pull_cost_2394, _push_pull_condition_2395, _push_pull_condition_2396, finch_size(D, 0), finch_size(D, 1), finch_size(_D_masked_2342, 0), finch_size(_D_masked_2342, 1))
                    _push_pull_cost_2392 = glam_release!(_push_pull_cost_2392, glam_args)
                    _push_pull_cost_2393 = glam_release!(_push_pull_cost_2393, glam_args)
                    _push_pull_cost_2394 = glam_release!(_push_pull_cost_2394, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                    if _push_pull_condition_2395[]
                        _push_pull_condition_2395 = glam_release!(_push_pull_condition_2395, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_2342, 0), finch_size(__G_L_2345_T_2390, 0), ))
                        _short_circuit_3229 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_2ae5268c8895476db245341f9bb1ef9b(_D_masked_2342, __G_L_2345_T_2390, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _short_circuit_3229, finch_size(_D_masked_2342, 0), finch_size(_D_masked_2342, 1), finch_size(__G_L_2345_T_2390, 0))
                        _D_masked_2342 = glam_release!(_D_masked_2342, glam_args)
                        _push_pull_condition_2396 = glam_release!(_push_pull_condition_2396, glam_args)
                        _short_circuit_3229 = glam_release!(_short_circuit_3229, glam_args)
                    else
                        _push_pull_condition_2395 = glam_release!(_push_pull_condition_2395, glam_args)
                        if _push_pull_condition_2396[]
                            _push_pull_condition_2396 = glam_release!(_push_pull_condition_2396, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_2342, 0), finch_size(_G_L_2345, 1), ))
                            (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_1f1073a1198a49b4b38255cc39d219a5(_D_masked_2342, _G_L_2345, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, finch_size(_D_masked_2342, 0), finch_size(_D_masked_2342, 1), finch_size(_G_L_2345, 1))
                            _D_masked_2342 = glam_release!(_D_masked_2342, glam_args)
                        else
                            _push_pull_condition_2396 = glam_release!(_push_pull_condition_2396, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_2342, 0), finch_size(__G_L_2345_T_2390, 0), ))
                            _short_circuit_3402 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_2ae5268c8895476db245341f9bb1ef9b(_D_masked_2342, __G_L_2345_T_2390, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _short_circuit_3402, finch_size(_D_masked_2342, 0), finch_size(_D_masked_2342, 1), finch_size(__G_L_2345_T_2390, 0))
                            _D_masked_2342 = glam_release!(_D_masked_2342, glam_args)
                            _short_circuit_3402 = glam_release!(_short_circuit_3402, glam_args)
                        end
                    end
                    _init_arg_2417 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _init_arg_2418 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _init_arg_2417, _init_arg_2418, _lo_2343, _start_2338, D, D_new, ) = kernel_2c7be819687b4c0e8324f9d148a20d45(_D_bucket_2341, D_new, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, _init_arg_2417, _init_arg_2418, finch_size(D_new, 0), finch_size(D_new, 1))
                    _init_arg_2417 = glam_release!(_init_arg_2417, glam_args)
                    _init_arg_2418 = glam_release!(_init_arg_2418, glam_args)
                    _changed_2415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _changed_2415, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_aca1990b534e4a4b9687805c1d277b1f(__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _changed_2415)
                    while _changed_2415[]
                        _changed_2415 = glam_release!(_changed_2415, glam_args)
                        __D_bucket_2341_prev_2416 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                        _D_masked_2342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                        _active_2361 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), ))
                        _push_pull_cost_2399 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2400 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_2341_prev_2416, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _active_2361, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _push_pull_condition_2401, _start_2338, D, D_new, ) = kernel_35f0c70d27dc4b6196cbdc8e7b6f97ff(_D_bucket_2341, _lo_2343, _hi_2344, __D_masked_2342_prev_2360, __G_L_2345_T_2390, _G_L_2345, __G_L_2345_stored_2391, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, _G_H_2348, _bucket_2339, _delta_2337, _start_2338, D, D_new, __D_bucket_2341_prev_2416, _D_masked_2342, _active_2361, _push_pull_cost_2399, _push_pull_cost_2400, _push_pull_condition_2401, finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), finch_size(__D_masked_2342_prev_2360, 0), finch_size(__D_masked_2342_prev_2360, 1), finch_size(_active_2361, 0), finch_size(_active_2361, 1))
                        _push_pull_cost_2399 = glam_release!(_push_pull_cost_2399, glam_args)
                        _push_pull_cost_2400 = glam_release!(_push_pull_cost_2400, glam_args)
                        if _push_pull_condition_2401[]
                            _push_pull_condition_2401 = glam_release!(_push_pull_condition_2401, glam_args)
                            _active_result_2368 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2361, 0), finch_size(__G_L_2345_T_2390, 0), ))
                            _short_circuit_3590 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_2341_prev_2416, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _active_result_2368, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_575c4888741a44c3aab47ae8513fbfb2(_active_2361, __G_L_2345_T_2390, __D_bucket_2341_prev_2416, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_stored_2391, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _active_result_2368, _short_circuit_3590, finch_size(_active_2361, 0), finch_size(_active_2361, 1), finch_size(__G_L_2345_T_2390, 0))
                            _active_2361 = glam_release!(_active_2361, glam_args)
                            _short_circuit_3590 = glam_release!(_short_circuit_3590, glam_args)
                        else
                            _push_pull_condition_2401 = glam_release!(_push_pull_condition_2401, glam_args)
                            _active_result_2368 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2361, 0), finch_size(_G_L_2345, 1), ))
                            (__D_bucket_2341_prev_2416, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _D_masked_2342, _G_H_2348, _G_L_2345, _active_result_2368, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_a4799c358c2b446181cc6bae801ba0d5(_active_2361, _G_L_2345, __D_bucket_2341_prev_2416, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _D_masked_2342, _G_H_2348, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, _active_result_2368, finch_size(_active_2361, 0), finch_size(_active_2361, 1), finch_size(_G_L_2345, 1))
                            _active_2361 = glam_release!(_active_2361, glam_args)
                        end
                        _D_new_new_2366 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_2368, 0), finch_size(_active_result_2368, 1), ))
                        _D_new_merged_2367 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_2368, 0), finch_size(_active_result_2368, 1), ))
                        _changed_2415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(D_new, glam_args)
                        (__D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_bucket_2341, _G_H_2348, _G_L_2345, _bucket_2339, _changed_2415, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, D_new, ) = kernel_59cde17ccba3466aa4990d676dd15162(_active_result_2368, _D_masked_2342, _G_L_2345, D_new, _D_bucket_2341, __D_bucket_2341_prev_2416, __D_masked_2342_prev_2360, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _G_H_2348, _bucket_2339, _delta_2337, _hi_2344, _lo_2343, _start_2338, D, _D_new_new_2366, _D_new_merged_2367, _changed_2415, finch_size(_active_result_2368, 0), finch_size(_active_result_2368, 1), finch_size(_D_masked_2342, 1), finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), finch_size(_D_new_merged_2367, 0), finch_size(_D_new_merged_2367, 1))
                        __D_bucket_2341_prev_2416 = glam_release!(__D_bucket_2341_prev_2416, glam_args)
                        _D_masked_2342 = glam_release!(_D_masked_2342, glam_args)
                        _D_new_new_2366 = glam_release!(_D_new_new_2366, glam_args)
                        _active_result_2368 = glam_release!(_active_result_2368, glam_args)
                    end
                    _changed_2415 = glam_release!(_changed_2415, glam_args)
                    break
                end
                _changed_2419 = glam_release!(_changed_2419, glam_args)
                _D_masked_2342 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_2363 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _push_pull_cost_2404 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _push_pull_cost_2405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_masked_2342, _G_H_2348, _G_L_2345, _active_2363, _bucket_2339, _delta_2337, _push_pull_condition_2406, _start_2338, D, D_new, ) = kernel_1a816fffc9ed4546b27b0ec6d1d400ad(D, _D_bucket_2341, _lo_2343, _hi_2344, __D_masked_2342_prev_2362, __G_H_2348_T_2402, _G_H_2348, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _G_L_2345, _bucket_2339, _delta_2337, _start_2338, D_new, _D_masked_2342, _active_2363, _push_pull_cost_2404, _push_pull_cost_2405, _push_pull_condition_2406, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_2341, 0), finch_size(_D_bucket_2341, 1), finch_size(__D_masked_2342_prev_2362, 0), finch_size(__D_masked_2342_prev_2362, 1), finch_size(_active_2363, 0), finch_size(_active_2363, 1))
                _D_bucket_2341 = glam_release!(_D_bucket_2341, glam_args)
                _hi_2344 = glam_release!(_hi_2344, glam_args)
                _lo_2343 = glam_release!(_lo_2343, glam_args)
                _push_pull_cost_2404 = glam_release!(_push_pull_cost_2404, glam_args)
                _push_pull_cost_2405 = glam_release!(_push_pull_cost_2405, glam_args)
                if _push_pull_condition_2406[]
                    _push_pull_condition_2406 = glam_release!(_push_pull_condition_2406, glam_args)
                    _active_result_2373 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2363, 0), finch_size(__G_H_2348_T_2402, 0), ))
                    _short_circuit_3812 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_masked_2342, _G_H_2348, _G_L_2345, _active_result_2373, _bucket_2339, _delta_2337, _start_2338, D, D_new, ) = kernel_0cee78988d1342ec9b32ff4ae1860cba(_active_2363, __G_H_2348_T_2402, __D_masked_2342_prev_2362, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_masked_2342, _G_H_2348, _G_L_2345, _bucket_2339, _delta_2337, _start_2338, D, D_new, _active_result_2373, _short_circuit_3812, finch_size(_active_2363, 0), finch_size(_active_2363, 1), finch_size(__G_H_2348_T_2402, 0))
                    _active_2363 = glam_release!(_active_2363, glam_args)
                    _short_circuit_3812 = glam_release!(_short_circuit_3812, glam_args)
                else
                    _push_pull_condition_2406 = glam_release!(_push_pull_condition_2406, glam_args)
                    _active_result_2373 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2363, 0), finch_size(_G_H_2348, 1), ))
                    (__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_masked_2342, _G_H_2348, _G_L_2345, _active_result_2373, _bucket_2339, _delta_2337, _start_2338, D, D_new, ) = kernel_4bdd7b9707aa4c33a7a66199e0cd2692(_active_2363, _G_H_2348, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _D_masked_2342, _G_L_2345, _bucket_2339, _delta_2337, _start_2338, D, D_new, _active_result_2373, finch_size(_active_2363, 0), finch_size(_active_2363, 1), finch_size(_G_H_2348, 1))
                    _active_2363 = glam_release!(_active_2363, glam_args)
                end
                _D_new_new_2371 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_2373, 0), finch_size(_active_result_2373, 1), ))
                _D_new_merged_2372 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_2373, 0), finch_size(_active_result_2373, 1), ))
                _remaining_2340 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (__D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _G_H_2348, _G_L_2345, _bucket_2339, _condition_2357, _delta_2337, _start_2338, D, D_new, ) = kernel_5032d2fe429e44d7b419ab4e0f68b3b7(_active_result_2373, _D_masked_2342, _G_H_2348, D_new, D, _bucket_2339, _start_2338, _delta_2337, __D_masked_2342_prev_2362, __G_H_2348_T_2402, __G_H_2348_stored_2403, __G_L_2345_T_2390, __G_L_2345_stored_2391, _G_L_2345, _D_new_new_2371, _D_new_merged_2372, _remaining_2340, _condition_2357, finch_size(_active_result_2373, 0), finch_size(_active_result_2373, 1), finch_size(_D_masked_2342, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_new_merged_2372, 0), finch_size(_D_new_merged_2372, 1))
                _D_masked_2342 = glam_release!(_D_masked_2342, glam_args)
                _D_new_new_2371 = glam_release!(_D_new_new_2371, glam_args)
                _active_result_2373 = glam_release!(_active_result_2373, glam_args)
                _remaining_2340 = glam_release!(_remaining_2340, glam_args)
            end
            _condition_2357 = glam_release!(_condition_2357, glam_args)
            break
        end
        _condition_2357 = glam_release!(_condition_2357, glam_args)
        _G_H_2348 = glam_release!(_G_H_2348, glam_args)
        _G_L_2345 = glam_release!(_G_L_2345, glam_args)
        _bucket_2339 = glam_release!(_bucket_2339, glam_args)
        _delta_2337 = glam_release!(_delta_2337, glam_args)
        _start_2338 = glam_release!(_start_2338, glam_args)
    else
        _condition_2359 = glam_release!(_condition_2359, glam_args)
        _init_arg_2429 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_2430 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_2429, _init_arg_2430, D, G, ) = kernel_d34b6ace7cb744b5a712b520f999e1af(D, G, _init_arg_2429, _init_arg_2430)
        _init_arg_2429 = glam_release!(_init_arg_2429, glam_args)
        _init_arg_2430 = glam_release!(_init_arg_2430, glam_args)
        _changed_2427 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2427, D, G, ) = kernel_fe444bd9c3af4e1eb09ea5080e0ee179(D, G, _changed_2427)
        while _changed_2427[]
            _changed_2427 = glam_release!(_changed_2427, glam_args)
            _D_prev_2364 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_2425 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_2426 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_prev_2364, _init_arg_2425, _init_arg_2426, D, D_new, G, ) = kernel_9aafc628c46540db9512fe2599b8eea2(D, G, _D_prev_2364, D_new, _init_arg_2425, _init_arg_2426, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _init_arg_2425 = glam_release!(_init_arg_2425, glam_args)
            _init_arg_2426 = glam_release!(_init_arg_2426, glam_args)
            _changed_2423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_2364, _changed_2423, D, D_new, G, ) = kernel_a2594c64f2684b7c9818508cb0dc4adc(_D_prev_2364, D, D_new, G, _changed_2423)
            while _changed_2423[]
                _changed_2423 = glam_release!(_changed_2423, glam_args)
                _D_prev_2424 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_2365 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_new_2381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_merged_2382 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_2423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_2364, _changed_2423, D, D_new, G, ) = kernel_f22e9fff49194fceae6ba5b1eb9ead76(D, _D_prev_2364, G, D_new, _D_prev_2424, _active_2365, _D_new_new_2381, _D_new_merged_2382, _changed_2423, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_2364, 0), finch_size(_D_prev_2364, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_2365, 0), finch_size(_active_2365, 1), finch_size(_D_new_merged_2382, 0), finch_size(_D_new_merged_2382, 1))
                _D_new_new_2381 = glam_release!(_D_new_new_2381, glam_args)
                _D_prev_2424 = glam_release!(_D_prev_2424, glam_args)
                _active_2365 = glam_release!(_active_2365, glam_args)
            end
            _changed_2423 = glam_release!(_changed_2423, glam_args)
            break
        end
        _changed_2427 = glam_release!(_changed_2427, glam_args)
    end
    return (D, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
