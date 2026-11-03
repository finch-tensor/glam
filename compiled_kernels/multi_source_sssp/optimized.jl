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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#3116 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#3117 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#3117, D, G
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
    Finch.@finch_kernel function kernel_75e0a36014a64745a49d4bbab5262037(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#3092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#3093 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#3104 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#3115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#3115, #delta#3088, #start#3089, D, G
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
    Finch.@finch_kernel function kernel_8cde72eaddcf4d2dbce417249f2f1430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#3106 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#3105, #condition#3109, #delta#3088, #start#3089, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ae063695696b49419aab0dbdc3024362(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3190 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3191 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #delta#3088, #hi#3108, #init_arg#3190, #init_arg#3191, #lo#3107, #start#3089, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d2a72f596cac4ee0bdb870af6c946557(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v9 .= Inf
        for v20 = 1:v12
            for v21 = 1:v13
                v9[v21,v20] <<Finch.initwrite(Inf)>>= v3[v21,v20]
            end
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v9,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v9,1)
        return v9,v4,v5,v1,v2,v8,v10,v11,v7,v0,v3,v6
    end
end)

# block kernel 4
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#3188 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #changed#3188, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cffdbfceed3c4d9fa35fea3889416fe8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 5
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#3152 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#3153 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#3154 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_condition#3155 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#3156 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #D_masked#3091, #G_T#3150, #G_stored#3151, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #push_pull_condition#3155, #push_pull_condition#3156, #start#3089, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_0e57607cdf544cf389fa74bae78875ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19,v20,v25,v26)
        v10 .= Inf
        for v29 = 1:v19
            for v30 = 1:v20
                v10[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v1[v30,v29] >= v2[]),(v1[v30,v29] < v3[])),v1[v30,v29],Inf)
            end
        end
        v11 .= Inf
        for v31 = 1:v25
            for v32 = 1:v26
                v11[v32,v31] <<Finch.initwrite(Inf)>>= v10[v32,v31]
            end
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= (finch_size(v10,0) * finch_size(v4,0))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((finch_size(v10,0) * min(finch_size(v10,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v10,1),finch_size(v5,0)),1)))
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= (finch_size(v4,0) * finch_size(v10,0))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= Finch.and((v12[] <= v13[]),(v12[] <= v14[]))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= Finch.and((v13[] < v12[]),(v13[] <= v14[]))
        return v11,v0,v10,v4,v6,v7,v8,v3,v2,v15,v16,v9,v1,v5
    end
end)

# block kernel 6
# arguments: #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3470 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_974b4135ba364bfa9612d87903d50076(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= Inf
        for v28 = 1:v14
            for v29 = 1:v16
                v13 .= Inf
                for v30 = 1:v15
                    v13[] <<min>>= (v0[v30,v28] + v1[v30,v29])
                end
                v12[v29,v28] <<min>>= v13[]
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 7
# arguments: #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_cf6667cb4f0d401a8a22331a35721261(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    for v29 = 1:v16
                        v12[v29,v27] <<min>>= (v0[v28,v27] + v1[v29,v28])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 8
# arguments: #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3601 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
# reuses kernel_974b4135ba364bfa9612d87903d50076

# block kernel 9
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3186 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3187 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #delta#3088, #hi#3108, #init_arg#3186, #init_arg#3187, #lo#3107, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_a2a910491d284556875bddf577d6428f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v16,v17)
        for v26 = 1:v16
            for v27 = 1:v17
                v0[v27,v26] <<min>>= v1[v27,v26]
            end
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v0,v3,v4,v5,v6,v7,v12,v13,v8,v9,v10,v1,v11
    end
end)

# block kernel 10
# arguments: ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#3184 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #changed#3184, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c1ca52a4fb934fd6868f6b4c114fcfd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3185 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#3159 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#3160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#3090_prev#3185, ##D_masked#3091_prev#3118, #D_bucket#3090, #D_masked#3091, #G_T#3150, #G_stored#3151, #active#3119, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #push_pull_condition#3161, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_e057f3b427fe4b678c37bf3540349123(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v34,v35)
        v12 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                v12[v37,v36] <<Finch.initwrite(Inf)>>= v0[v37,v36]
            end
        end
        v13 .= Inf
        for v38 = 1:v18
            for v39 = 1:v19
                v13[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v39,v38] >= v1[]),(v0[v39,v38] < v2[])),v0[v39,v38],Inf)
            end
        end
        v14 .= Inf
        for v40 = 1:v20
            for v41 = 1:v21
                if !isequal(ifelse(!isequal(v3[v41,v40],v13[v41,v40]),0,Inf),Inf)
                    v14[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v41,v40],v13[v41,v40]),0,Inf)
                end
            end
        end
        for v42 = 1:v34
            for v43 = 1:v35
                if !isequal(v14[v43,v42],Inf)
                    v3[v43,v42] := v13[v43,v42]
                end
            end
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= (finch_size(v14,0) * finch_size(v4,0))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((finch_size(v14,0) * min(finch_size(v14,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v14,1),finch_size(v5,0)),1)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v12,v3,v0,v13,v4,v6,v14,v7,v8,v2,v1,v17,v9,v10,v11,v5
    end
end)

# block kernel 12
# arguments: #active#3119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3185 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#3128 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3747 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#3090_prev#3185, ##D_masked#3091_prev#3118, #D_bucket#3090, #D_masked#3091, #G_T#3150, #G_stored#3151, #active_result#3128, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_66ae849a450e44468da05bb15feff483(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #active#3119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3185 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3128 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#3090_prev#3185, ##D_masked#3091_prev#3118, #D_bucket#3090, #D_masked#3091, #G_T#3150, #G_stored#3151, #active_result#3128, #bucket#3105, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_2d0ba3a584e24c019dfccded1fd55d31(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
        return v2,v3,v4,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 14
# arguments: #active_result#3128 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3185 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3118 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#3126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#3127 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3184 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3118, #D_bucket#3090, #G_T#3150, #G_stored#3151, #bucket#3105, #changed#3184, #delta#3088, #hi#3108, #lo#3107, #start#3089, D, D_new, G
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
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_0d28197c2f454313a1c93baf6ace8e2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27,v38,v39)
        v15 .= Inf
        for v40 = 1:v18
            for v41 = 1:v21
                if !isequal(v1[v41,v40],Inf)
                    for v42 = 1:v19
                        v15[v42,v40] <<min>>= (ifelse(!isequal(v0[Finch.follow(v42),v40],Inf),0,Inf) + v1[v41,v40] + v2[v42,v41])
                    end
                end
            end
        end
        v16 .= Inf
        for v43 = 1:v18
            for v44 = 1:v19
                v16[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v44,v43],Inf),v15[v44,v43],v3[v44,v43])
            end
        end
        for v45 = 1:v38
            for v46 = 1:v39
                v4[v46,v45] <<min>>= v16[v46,v45]
            end
        end
        v17 .= false
        for v47 = 1:v26
            for v48 = 1:v27
                v17[] |= !isequal(v4[v48,v47],v5[v48,v47])
            end
        end
        return v6,v4,v7,v8,v9,v17,v10,v11,v12,v13,v14,v16,v2
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#3105 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#3150 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#3151 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#3106 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#3150, #G_stored#3151, #bucket#3105, #condition#3109, #delta#3088, #start#3089, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d578127e076a4e45ad2cdc17d9401d65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v18 = 1:v12
            for v19 = 1:v13
                v0[v19,v18] <<min>>= v1[v19,v18]
            end
        end
        v2[] += 1
        v8 .= 0
        for v20 = 1:v10
            for v21 = 1:v11
                v8[] += Finch.and((v0[v21,v20] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v21,v20],Inf))
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v5,v6,v2,v9,v4,v3,v0,v7
    end
end)

# block kernel 16
# arguments: #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#3111 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3114 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#3101, #G_L#3098, #bucket#3110, #condition#3114, #delta#3088, #start#3089, D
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
    Finch.@finch_kernel function kernel_d2d06cd3ef30491fa104adeb6bdc10cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 17
# arguments: #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3198 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3199 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #init_arg#3198, #init_arg#3199, #lo#3112, #start#3089, D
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
    Finch.@finch_kernel function kernel_78ba000515114510ae6596179d1f1d87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 18
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #changed#3196, #delta#3088, #hi#3113, #lo#3112, #start#3089, D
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
    Finch.@finch_kernel function kernel_2db865c67c834ae7a20ec7a4721c3474(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 19
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#3091_prev#3120, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_674cebfee64f417f924e3435564b5306(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13,v14,v16,v19,v20,v21,v22)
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

# block kernel 20
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3162 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3163 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3194 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3195 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#3091_prev#3120, ##G_L#3098_T#3162, ##G_L#3098_stored#3163, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #init_arg#3194, #init_arg#3195, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_da94f1a9d68a48619bddfbabe4e7639e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v13,v14,v9,v10,v11,v12
    end
end)

# block kernel 21
# arguments: ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3162 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3163 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3192 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3120, ##G_L#3098_T#3162, ##G_L#3098_stored#3163, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #changed#3192, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_d736f6352c1347ccb683cd8627c48689(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 22
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3162 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3163 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3193 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#3164 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#3165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3166 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#3090_prev#3193, ##D_masked#3091_prev#3120, ##G_L#3098_T#3162, ##G_L#3098_stored#3163, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #active#3121, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #push_pull_condition#3166, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_9d26ca4b69584fb9bb669dadcf7673be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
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

# block kernel 23
# arguments: #active#3121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3162 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3193 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3163 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3141 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4229 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#3090_prev#3193, ##D_masked#3091_prev#3120, ##G_L#3098_T#3162, ##G_L#3098_stored#3163, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #active_result#3141, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_42ab938caa1c4e298076fb99d23b3672(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 24
# arguments: #active#3121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3193 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3162 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3163 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3141 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#3090_prev#3193, ##D_masked#3091_prev#3120, ##G_L#3098_T#3162, ##G_L#3098_stored#3163, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #active_result#3141, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_931e4ec52e05459bb54dc706f5fb7819(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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

# block kernel 25
# arguments: #active_result#3141 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3193 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3162 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3163 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#3139 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#3140 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3192 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3120, ##G_L#3098_T#3162, ##G_L#3098_stored#3163, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #changed#3192, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_03df0c4ab0e64c8d99790305e5cc08a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v27,v28,v41,v42)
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

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#3111 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3114 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3122, #G_H#3101, #G_L#3098, #bucket#3110, #condition#3114, #delta#3088, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_069765ba57e94af58fda22374f59395e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v21,v22,v23,v24)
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

# block kernel 27
# arguments: #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3206 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3207 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #init_arg#3206, #init_arg#3207, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_9a3f3074de164b11bcb7827ac9c7f17e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 28
# arguments: ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3204 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #changed#3204, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_cb6784c4e57046b1bc018509e6366cfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 29
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#3169 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#3170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#3171 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_condition#3172 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#3173 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #push_pull_condition#3172, #push_pull_condition#3173, #start#3089, D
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
    Finch.@finch_kernel function kernel_c0503fdbd5504c0397093f8886631fe4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v23,v24,v35,v36)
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

# block kernel 30
# arguments: #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4653 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_ef8686b9749f48d19a696e1c3e77ed70(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 31
# arguments: #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_4343844c1cb64893978c41345431ee5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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

# block kernel 32
# arguments: #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4826 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
# reuses kernel_ef8686b9749f48d19a696e1c3e77ed70

# block kernel 33
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3202 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3203 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #delta#3088, #hi#3113, #init_arg#3202, #init_arg#3203, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_ffd8c0e231424309be338514c9c51df4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v21)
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

# block kernel 34
# arguments: ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3200 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #changed#3200, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_0bc2437d5f03458ab6ad7829c81befd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 35
# arguments: #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3201 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#3176 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#3177 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3178 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#3090_prev#3201, ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #active#3121, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #push_pull_condition#3178, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_7f7511d916b94a6faa974f56f866d8a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v44,v45)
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

# block kernel 36
# arguments: #active#3121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3201 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#5014 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#3090_prev#3201, ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #active_result#3133, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_bb71b18c099b4b1ab4d59e474169edde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

# block kernel 37
# arguments: #active#3121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3201 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#3090_prev#3201, ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #D_masked#3091, #G_H#3101, #G_L#3098, #active_result#3133, #bucket#3110, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_be381c102de94b9d9565dfaad643baa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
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

# block kernel 38
# arguments: #active_result#3133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#3090_prev#3201 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3120 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#3131 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#3132 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3200 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3120, ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_bucket#3090, #G_H#3101, #G_L#3098, #bucket#3110, #changed#3200, #delta#3088, #hi#3113, #lo#3112, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_0fc0ff1b6b644b51af77268152c4c414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v30,v31,v48,v49)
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

# block kernel 39
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#3090 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#3112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#3113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#3181 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#3182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#3183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_masked#3091, #G_H#3101, #G_L#3098, #active#3123, #bucket#3110, #delta#3088, #push_pull_condition#3183, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_04ccf9ff4a184101ac2bfc10adbe242f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v38,v39)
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

# block kernel 40
# arguments: #active#3123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3138 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#5236 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_masked#3091, #G_H#3101, #G_L#3098, #active_result#3138, #bucket#3110, #delta#3088, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_92ee9404f8584d499bd3623ea9b69def(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 41
# arguments: #active#3123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#3138 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #D_masked#3091, #G_H#3101, #G_L#3098, #active_result#3138, #bucket#3110, #delta#3088, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_01f064a66fc641eea31b5174d695aa17(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

# block kernel 42
# arguments: #active_result#3138 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_masked#3091 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#3101 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#3110 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3089 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#3088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#3091_prev#3122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_T#3179 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#3101_stored#3180 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#3098_T#3167 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#3098_stored#3168 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#3098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#3136 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#3137 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#3111 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3114 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#3091_prev#3122, ##G_H#3101_T#3179, ##G_H#3101_stored#3180, ##G_L#3098_T#3167, ##G_L#3098_stored#3168, #G_H#3101, #G_L#3098, #bucket#3110, #condition#3114, #delta#3088, #start#3089, D, D_new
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
    Finch.@finch_kernel function kernel_1ea44bb07682437f80c7f1d8c30ecae9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27,v38,v39)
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

# block kernel 43
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3214 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3215 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#3214, #init_arg#3215, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_37786596e14949a89f7423adc5a26bad(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 44
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#3212 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#3212, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_055609e3d0c142e09fd2291bcc04f2f0(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 45
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#3210 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3211 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#3124, #init_arg#3210, #init_arg#3211, D, D_new, G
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
    Finch.@finch_kernel function kernel_a66d2b19b0524aa6ac9f69000eede88a(v0,v1,v2,v3,v4,v5,v6,v7,v9,v12,v13)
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

# block kernel 46
# arguments: #D_prev#3124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#3208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#3124, #changed#3208, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c04a9b65bddb4858910c55fba45cf393(v0,v1,v2,v3,v4)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v2,v3
    end
end)

# block kernel 47
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3124 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#3209 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#3125 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#3146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#3147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#3208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#3124, #changed#3208, D, D_new, G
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
    Finch.@finch_kernel function kernel_bf847841c97247ce94f1d6b7355b6aa7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v19,v20,v23,v24)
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
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_3116, _condition_3117, _total_3092, _count_3093, _delta_3088, _start_3089, _ok_3104, _condition_3115, _bucket_3105, _remaining_3106, _condition_3109, _G_T_3150, _G_stored_3151, _lo_3107, _hi_3108, _D_bucket_3090, _init_arg_3190, _init_arg_3191, _changed_3188, _D_masked_3091, __D_masked_3091_prev_3118, _push_pull_cost_3152, _push_pull_cost_3153, _push_pull_cost_3154, _push_pull_condition_3155, _push_pull_condition_3156, D_new, _short_circuit_3470, _short_circuit_3601, _init_arg_3186, _init_arg_3187, _changed_3184, __D_bucket_3090_prev_3185, _active_3119, _push_pull_cost_3159, _push_pull_cost_3160, _push_pull_condition_3161, _active_result_3128, _short_circuit_3747, _D_new_new_3126, _D_new_merged_3127, _G_L_3098, _G_H_3101, _bucket_3110, _remaining_3111, _condition_3114, _lo_3112, _hi_3113, _init_arg_3198, _init_arg_3199, _changed_3196, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _init_arg_3194, _init_arg_3195, _changed_3192, __D_bucket_3090_prev_3193, _active_3121, _push_pull_cost_3164, _push_pull_cost_3165, _push_pull_condition_3166, _active_result_3141, _short_circuit_4229, _D_new_new_3139, _D_new_merged_3140, __D_masked_3091_prev_3122, __G_L_3098_T_3167, __G_L_3098_stored_3168, __G_H_3101_T_3179, __G_H_3101_stored_3180, _init_arg_3206, _init_arg_3207, _changed_3204, _push_pull_cost_3169, _push_pull_cost_3170, _push_pull_cost_3171, _push_pull_condition_3172, _push_pull_condition_3173, _short_circuit_4653, _short_circuit_4826, _init_arg_3202, _init_arg_3203, _changed_3200, __D_bucket_3090_prev_3201, _push_pull_cost_3176, _push_pull_cost_3177, _push_pull_condition_3178, _active_result_3133, _short_circuit_5014, _D_new_new_3131, _D_new_merged_3132, _active_3123, _push_pull_cost_3181, _push_pull_cost_3182, _push_pull_condition_3183, _active_result_3138, _short_circuit_5236, _D_new_new_3136, _D_new_merged_3137, _init_arg_3214, _init_arg_3215, _changed_3212, _D_prev_3124, _init_arg_3210, _init_arg_3211, _changed_3208, _D_prev_3209, _active_3125, _D_new_new_3146, _D_new_merged_3147
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_3116 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_3117 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_3117, D, G, ) = kernel_75e0a36014a64745a49d4bbab5262037(S, G, D, _ok_3116, _condition_3117, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_3116 = glam_release!(_ok_3116, glam_args)
    if _condition_3117[]
        _condition_3117 = glam_release!(_condition_3117, glam_args)
        _total_3092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_3093 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_3088 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_3089 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _ok_3104 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_3115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_3115, _delta_3088, _start_3089, D, G, ) = kernel_8cde72eaddcf4d2dbce417249f2f1430(G, D, _total_3092, _count_3093, _delta_3088, _start_3089, _ok_3104, _condition_3115, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_3093 = glam_release!(_count_3093, glam_args)
        _ok_3104 = glam_release!(_ok_3104, glam_args)
        _total_3092 = glam_release!(_total_3092, glam_args)
        if _condition_3115[]
            _condition_3115 = glam_release!(_condition_3115, glam_args)
            _bucket_3105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_3106 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_3109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_3105, _condition_3109, _delta_3088, _start_3089, D, G, ) = kernel_ae063695696b49419aab0dbdc3024362(_delta_3088, _start_3089, D, G, _bucket_3105, _remaining_3106, _condition_3109)
            _remaining_3106 = glam_release!(_remaining_3106, glam_args)
            _G_T_3150 = glam_transpose(G)
            _G_stored_3151 = glam_stored(G)
            while _condition_3109[]
                _condition_3109 = glam_release!(_condition_3109, glam_args)
                _lo_3107 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_3108 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_3090 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_3190 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_3191 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (_D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _init_arg_3190, _init_arg_3191, _lo_3107, _start_3089, D, G, ) = kernel_d2a72f596cac4ee0bdb870af6c946557(_start_3089, _bucket_3105, _delta_3088, D, _G_T_3150, _G_stored_3151, G, _lo_3107, _hi_3108, _D_bucket_3090, _init_arg_3190, _init_arg_3191, finch_size(D, 0), finch_size(D, 1))
                _init_arg_3190 = glam_release!(_init_arg_3190, glam_args)
                _init_arg_3191 = glam_release!(_init_arg_3191, glam_args)
                _changed_3188 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _changed_3188, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, G, ) = kernel_cffdbfceed3c4d9fa35fea3889416fe8(_D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, G, _changed_3188)
                while _changed_3188[]
                    _changed_3188 = glam_release!(_changed_3188, glam_args)
                    _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_masked_3091_prev_3118 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _push_pull_cost_3152 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_3153 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_3154 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_3155 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_3156 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_3091_prev_3118, _D_bucket_3090, _D_masked_3091, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _push_pull_condition_3155, _push_pull_condition_3156, _start_3089, D, G, ) = kernel_0e57607cdf544cf389fa74bae78875ed(_D_bucket_3090, D, _lo_3107, _hi_3108, _G_T_3150, G, _G_stored_3151, _bucket_3105, _delta_3088, _start_3089, _D_masked_3091, __D_masked_3091_prev_3118, _push_pull_cost_3152, _push_pull_cost_3153, _push_pull_cost_3154, _push_pull_condition_3155, _push_pull_condition_3156, finch_size(D, 0), finch_size(D, 1), finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1))
                    _push_pull_cost_3152 = glam_release!(_push_pull_cost_3152, glam_args)
                    _push_pull_cost_3153 = glam_release!(_push_pull_cost_3153, glam_args)
                    _push_pull_cost_3154 = glam_release!(_push_pull_cost_3154, glam_args)
                    if _push_pull_condition_3155[]
                        _push_pull_condition_3155 = glam_release!(_push_pull_condition_3155, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_3091, 0), finch_size(_G_T_3150, 0), ))
                        _short_circuit_3470 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_974b4135ba364bfa9612d87903d50076(_D_masked_3091, _G_T_3150, __D_masked_3091_prev_3118, _D_bucket_3090, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, G, D_new, _short_circuit_3470, finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(_G_T_3150, 0))
                        _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                        _push_pull_condition_3156 = glam_release!(_push_pull_condition_3156, glam_args)
                        _short_circuit_3470 = glam_release!(_short_circuit_3470, glam_args)
                    else
                        _push_pull_condition_3155 = glam_release!(_push_pull_condition_3155, glam_args)
                        if _push_pull_condition_3156[]
                            _push_pull_condition_3156 = glam_release!(_push_pull_condition_3156, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_3091, 0), finch_size(G, 1), ))
                            (__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_cf6667cb4f0d401a8a22331a35721261(_D_masked_3091, G, __D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(G, 1))
                            _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                        else
                            _push_pull_condition_3156 = glam_release!(_push_pull_condition_3156, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_3091, 0), finch_size(_G_T_3150, 0), ))
                            _short_circuit_3601 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_974b4135ba364bfa9612d87903d50076(_D_masked_3091, _G_T_3150, __D_masked_3091_prev_3118, _D_bucket_3090, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, G, D_new, _short_circuit_3601, finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(_G_T_3150, 0))
                            _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                            _short_circuit_3601 = glam_release!(_short_circuit_3601, glam_args)
                        end
                    end
                    _init_arg_3186 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _init_arg_3187 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _init_arg_3186, _init_arg_3187, _lo_3107, _start_3089, D, D_new, G, ) = kernel_a2a910491d284556875bddf577d6428f(_D_bucket_3090, D_new, __D_masked_3091_prev_3118, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, G, _init_arg_3186, _init_arg_3187, finch_size(D_new, 0), finch_size(D_new, 1))
                    _init_arg_3186 = glam_release!(_init_arg_3186, glam_args)
                    _init_arg_3187 = glam_release!(_init_arg_3187, glam_args)
                    _changed_3184 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _changed_3184, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_c1ca52a4fb934fd6868f6b4c114fcfd1(__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, _changed_3184)
                    while _changed_3184[]
                        _changed_3184 = glam_release!(_changed_3184, glam_args)
                        __D_bucket_3090_prev_3185 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                        _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                        _active_3119 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                        _push_pull_cost_3159 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_3160 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_3161 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_3090_prev_3185, __D_masked_3091_prev_3118, _D_bucket_3090, _D_masked_3091, _G_T_3150, _G_stored_3151, _active_3119, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _push_pull_condition_3161, _start_3089, D, D_new, G, ) = kernel_e057f3b427fe4b678c37bf3540349123(_D_bucket_3090, _lo_3107, _hi_3108, __D_masked_3091_prev_3118, _G_T_3150, G, _G_stored_3151, _bucket_3105, _delta_3088, _start_3089, D, D_new, __D_bucket_3090_prev_3185, _D_masked_3091, _active_3119, _push_pull_cost_3159, _push_pull_cost_3160, _push_pull_condition_3161, finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(__D_masked_3091_prev_3118, 0), finch_size(__D_masked_3091_prev_3118, 1), finch_size(_active_3119, 0), finch_size(_active_3119, 1))
                        _push_pull_cost_3159 = glam_release!(_push_pull_cost_3159, glam_args)
                        _push_pull_cost_3160 = glam_release!(_push_pull_cost_3160, glam_args)
                        if _push_pull_condition_3161[]
                            _push_pull_condition_3161 = glam_release!(_push_pull_condition_3161, glam_args)
                            _active_result_3128 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3119, 0), finch_size(_G_T_3150, 0), ))
                            _short_circuit_3747 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_3090_prev_3185, __D_masked_3091_prev_3118, _D_bucket_3090, _D_masked_3091, _G_T_3150, _G_stored_3151, _active_result_3128, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_66ae849a450e44468da05bb15feff483(_active_3119, _G_T_3150, __D_bucket_3090_prev_3185, __D_masked_3091_prev_3118, _D_bucket_3090, _D_masked_3091, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, _active_result_3128, _short_circuit_3747, finch_size(_active_3119, 0), finch_size(_active_3119, 1), finch_size(_G_T_3150, 0))
                            _active_3119 = glam_release!(_active_3119, glam_args)
                            _short_circuit_3747 = glam_release!(_short_circuit_3747, glam_args)
                        else
                            _push_pull_condition_3161 = glam_release!(_push_pull_condition_3161, glam_args)
                            _active_result_3128 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3119, 0), finch_size(G, 1), ))
                            (__D_bucket_3090_prev_3185, __D_masked_3091_prev_3118, _D_bucket_3090, _D_masked_3091, _G_T_3150, _G_stored_3151, _active_result_3128, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_2d0ba3a584e24c019dfccded1fd55d31(_active_3119, G, __D_bucket_3090_prev_3185, __D_masked_3091_prev_3118, _D_bucket_3090, _D_masked_3091, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, _active_result_3128, finch_size(_active_3119, 0), finch_size(_active_3119, 1), finch_size(G, 1))
                            _active_3119 = glam_release!(_active_3119, glam_args)
                        end
                        _D_new_new_3126 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3128, 0), finch_size(_active_result_3128, 1), ))
                        _D_new_merged_3127 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3128, 0), finch_size(_active_result_3128, 1), ))
                        _changed_3184 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(D_new, glam_args)
                        (__D_masked_3091_prev_3118, _D_bucket_3090, _G_T_3150, _G_stored_3151, _bucket_3105, _changed_3184, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, D_new, G, ) = kernel_0d28197c2f454313a1c93baf6ace8e2c(_active_result_3128, _D_masked_3091, G, D_new, _D_bucket_3090, __D_bucket_3090_prev_3185, __D_masked_3091_prev_3118, _G_T_3150, _G_stored_3151, _bucket_3105, _delta_3088, _hi_3108, _lo_3107, _start_3089, D, _D_new_new_3126, _D_new_merged_3127, _changed_3184, finch_size(_active_result_3128, 0), finch_size(_active_result_3128, 1), finch_size(_D_masked_3091, 1), finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(_D_new_merged_3127, 0), finch_size(_D_new_merged_3127, 1))
                        __D_bucket_3090_prev_3185 = glam_release!(__D_bucket_3090_prev_3185, glam_args)
                        _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                        _D_new_new_3126 = glam_release!(_D_new_new_3126, glam_args)
                        _active_result_3128 = glam_release!(_active_result_3128, glam_args)
                    end
                    _changed_3184 = glam_release!(_changed_3184, glam_args)
                    break
                end
                _changed_3188 = glam_release!(_changed_3188, glam_args)
                _remaining_3106 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_3109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_T_3150, _G_stored_3151, _bucket_3105, _condition_3109, _delta_3088, _start_3089, D, G, ) = kernel_d578127e076a4e45ad2cdc17d9401d65(D, _D_bucket_3090, _bucket_3105, _start_3089, _delta_3088, _G_T_3150, _G_stored_3151, G, _remaining_3106, _condition_3109, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1))
                _D_bucket_3090 = glam_release!(_D_bucket_3090, glam_args)
                _hi_3108 = glam_release!(_hi_3108, glam_args)
                _lo_3107 = glam_release!(_lo_3107, glam_args)
                _remaining_3106 = glam_release!(_remaining_3106, glam_args)
            end
            _condition_3109 = glam_release!(_condition_3109, glam_args)
            _G_T_3150 = glam_release!(_G_T_3150, glam_args)
            _G_stored_3151 = glam_release!(_G_stored_3151, glam_args)
            _bucket_3105 = glam_release!(_bucket_3105, glam_args)
            _delta_3088 = glam_release!(_delta_3088, glam_args)
            _start_3089 = glam_release!(_start_3089, glam_args)
        else
            _condition_3115 = glam_release!(_condition_3115, glam_args)
            _G_L_3098 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_3101 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_3110 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_3111 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_3114 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_3101, _G_L_3098, _bucket_3110, _condition_3114, _delta_3088, _start_3089, D, ) = kernel_d2d06cd3ef30491fa104adeb6bdc10cf(_delta_3088, G, _start_3089, D, _G_L_3098, _G_H_3101, _bucket_3110, _remaining_3111, _condition_3114, finch_size(G, 0), finch_size(G, 1))
            _remaining_3111 = glam_release!(_remaining_3111, glam_args)
            while _condition_3114[]
                _condition_3114 = glam_release!(_condition_3114, glam_args)
                _lo_3112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_3113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_3090 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_3198 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _init_arg_3199 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (_D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _init_arg_3198, _init_arg_3199, _lo_3112, _start_3089, D, ) = kernel_78ba000515114510ae6596179d1f1d87(_start_3089, _bucket_3110, _delta_3088, D, _G_H_3101, _G_L_3098, _lo_3112, _hi_3113, _D_bucket_3090, _init_arg_3198, _init_arg_3199, finch_size(D, 0), finch_size(D, 1))
                _init_arg_3198 = glam_release!(_init_arg_3198, glam_args)
                _init_arg_3199 = glam_release!(_init_arg_3199, glam_args)
                _changed_3196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _changed_3196, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, ) = kernel_2db865c67c834ae7a20ec7a4721c3474(_D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, _changed_3196)
                while _changed_3196[]
                    _changed_3196 = glam_release!(_changed_3196, glam_args)
                    _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(D, 1), ))
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                    (__D_masked_3091_prev_3120, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_674cebfee64f417f924e3435564b5306(_D_bucket_3090, D, _lo_3112, _hi_3113, _G_L_3098, _G_H_3101, _bucket_3110, _delta_3088, _start_3089, _D_masked_3091, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(_G_L_3098, 1), finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                    __G_L_3098_T_3162 = glam_transpose(_G_L_3098)
                    __G_L_3098_stored_3163 = glam_stored(_G_L_3098)
                    _init_arg_3194 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _init_arg_3195 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _init_arg_3194, _init_arg_3195, _lo_3112, _start_3089, D, D_new, ) = kernel_da94f1a9d68a48619bddfbabe4e7639e(_D_bucket_3090, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _init_arg_3194, _init_arg_3195)
                    _init_arg_3194 = glam_release!(_init_arg_3194, glam_args)
                    _init_arg_3195 = glam_release!(_init_arg_3195, glam_args)
                    _changed_3192 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _changed_3192, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_d736f6352c1347ccb683cd8627c48689(__D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _changed_3192)
                    while _changed_3192[]
                        _changed_3192 = glam_release!(_changed_3192, glam_args)
                        __D_bucket_3090_prev_3193 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                        _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                        _active_3121 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                        _push_pull_cost_3164 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_3165 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_3166 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_3090_prev_3193, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _active_3121, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _push_pull_condition_3166, _start_3089, D, D_new, ) = kernel_9d26ca4b69584fb9bb669dadcf7673be(_D_bucket_3090, _lo_3112, _hi_3113, __D_masked_3091_prev_3120, __G_L_3098_T_3162, _G_L_3098, __G_L_3098_stored_3163, _G_H_3101, _bucket_3110, _delta_3088, _start_3089, D, D_new, __D_bucket_3090_prev_3193, _D_masked_3091, _active_3121, _push_pull_cost_3164, _push_pull_cost_3165, _push_pull_condition_3166, finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(__D_masked_3091_prev_3120, 0), finch_size(__D_masked_3091_prev_3120, 1), finch_size(_active_3121, 0), finch_size(_active_3121, 1))
                        _push_pull_cost_3164 = glam_release!(_push_pull_cost_3164, glam_args)
                        _push_pull_cost_3165 = glam_release!(_push_pull_cost_3165, glam_args)
                        if _push_pull_condition_3166[]
                            _push_pull_condition_3166 = glam_release!(_push_pull_condition_3166, glam_args)
                            _active_result_3141 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3121, 0), finch_size(__G_L_3098_T_3162, 0), ))
                            _short_circuit_4229 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_3090_prev_3193, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _active_result_3141, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_42ab938caa1c4e298076fb99d23b3672(_active_3121, __G_L_3098_T_3162, __D_bucket_3090_prev_3193, __D_masked_3091_prev_3120, __G_L_3098_stored_3163, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _active_result_3141, _short_circuit_4229, finch_size(_active_3121, 0), finch_size(_active_3121, 1), finch_size(__G_L_3098_T_3162, 0))
                            _active_3121 = glam_release!(_active_3121, glam_args)
                            _short_circuit_4229 = glam_release!(_short_circuit_4229, glam_args)
                        else
                            _push_pull_condition_3166 = glam_release!(_push_pull_condition_3166, glam_args)
                            _active_result_3141 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3121, 0), finch_size(_G_L_3098, 1), ))
                            (__D_bucket_3090_prev_3193, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _active_result_3141, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_931e4ec52e05459bb54dc706f5fb7819(_active_3121, _G_L_3098, __D_bucket_3090_prev_3193, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _D_masked_3091, _G_H_3101, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _active_result_3141, finch_size(_active_3121, 0), finch_size(_active_3121, 1), finch_size(_G_L_3098, 1))
                            _active_3121 = glam_release!(_active_3121, glam_args)
                        end
                        _D_new_new_3139 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3141, 0), finch_size(_active_result_3141, 1), ))
                        _D_new_merged_3140 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3141, 0), finch_size(_active_result_3141, 1), ))
                        _changed_3192 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(D_new, glam_args)
                        (__D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _changed_3192, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_03df0c4ab0e64c8d99790305e5cc08a2(_active_result_3141, _D_masked_3091, _G_L_3098, D_new, _D_bucket_3090, __D_bucket_3090_prev_3193, __D_masked_3091_prev_3120, __G_L_3098_T_3162, __G_L_3098_stored_3163, _G_H_3101, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, _D_new_new_3139, _D_new_merged_3140, _changed_3192, finch_size(_active_result_3141, 0), finch_size(_active_result_3141, 1), finch_size(_D_masked_3091, 1), finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(_D_new_merged_3140, 0), finch_size(_D_new_merged_3140, 1))
                        __D_bucket_3090_prev_3193 = glam_release!(__D_bucket_3090_prev_3193, glam_args)
                        _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                        _D_new_new_3139 = glam_release!(_D_new_new_3139, glam_args)
                        _active_result_3141 = glam_release!(_active_result_3141, glam_args)
                    end
                    _changed_3192 = glam_release!(_changed_3192, glam_args)
                    break
                end
                _changed_3196 = glam_release!(_changed_3196, glam_args)
                _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_3111 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_3114 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_3091_prev_3122, _G_H_3101, _G_L_3098, _bucket_3110, _condition_3114, _delta_3088, _start_3089, D, D_new, ) = kernel_069765ba57e94af58fda22374f59395e(D, _D_bucket_3090, _lo_3112, _hi_3113, _G_H_3101, _bucket_3110, _start_3089, _delta_3088, _G_L_3098, _D_masked_3091, D_new, _remaining_3111, _condition_3114, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(_G_H_3101, 1), finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                _D_bucket_3090 = glam_release!(_D_bucket_3090, glam_args)
                _hi_3113 = glam_release!(_hi_3113, glam_args)
                _lo_3112 = glam_release!(_lo_3112, glam_args)
                _remaining_3111 = glam_release!(_remaining_3111, glam_args)
                __G_L_3098_T_3167 = glam_transpose(_G_L_3098)
                __G_L_3098_stored_3168 = glam_stored(_G_L_3098)
                __G_H_3101_T_3179 = glam_transpose(_G_H_3101)
                __G_H_3101_stored_3180 = glam_stored(_G_H_3101)
                while _condition_3114[]
                    _condition_3114 = glam_release!(_condition_3114, glam_args)
                    _lo_3112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_3113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_3090 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _init_arg_3206 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _init_arg_3207 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _init_arg_3206, _init_arg_3207, _lo_3112, _start_3089, D, D_new, ) = kernel_9a3f3074de164b11bcb7827ac9c7f17e(_start_3089, _bucket_3110, _delta_3088, D, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _G_H_3101, _G_L_3098, D_new, _lo_3112, _hi_3113, _D_bucket_3090, _init_arg_3206, _init_arg_3207, finch_size(D, 0), finch_size(D, 1))
                    _init_arg_3206 = glam_release!(_init_arg_3206, glam_args)
                    _init_arg_3207 = glam_release!(_init_arg_3207, glam_args)
                    _changed_3204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _changed_3204, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_cb6784c4e57046b1bc018509e6366cfc(__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _changed_3204)
                    while _changed_3204[]
                        _changed_3204 = glam_release!(_changed_3204, glam_args)
                        _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_masked_3091_prev_3120 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _push_pull_cost_3169 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_3170 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_3171 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_condition_3172 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _push_pull_condition_3173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _push_pull_condition_3172, _push_pull_condition_3173, _start_3089, D, ) = kernel_c0503fdbd5504c0397093f8886631fe4(_D_bucket_3090, D, _lo_3112, _hi_3113, __G_L_3098_T_3167, _G_L_3098, __G_L_3098_stored_3168, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, _G_H_3101, _bucket_3110, _delta_3088, _start_3089, _D_masked_3091, __D_masked_3091_prev_3120, _push_pull_cost_3169, _push_pull_cost_3170, _push_pull_cost_3171, _push_pull_condition_3172, _push_pull_condition_3173, finch_size(D, 0), finch_size(D, 1), finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1))
                        _push_pull_cost_3169 = glam_release!(_push_pull_cost_3169, glam_args)
                        _push_pull_cost_3170 = glam_release!(_push_pull_cost_3170, glam_args)
                        _push_pull_cost_3171 = glam_release!(_push_pull_cost_3171, glam_args)
                        D_new = glam_release!(D_new, glam_args)
                        if _push_pull_condition_3172[]
                            _push_pull_condition_3172 = glam_release!(_push_pull_condition_3172, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_3091, 0), finch_size(__G_L_3098_T_3167, 0), ))
                            _short_circuit_4653 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_ef8686b9749f48d19a696e1c3e77ed70(_D_masked_3091, __G_L_3098_T_3167, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _short_circuit_4653, finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(__G_L_3098_T_3167, 0))
                            _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                            _push_pull_condition_3173 = glam_release!(_push_pull_condition_3173, glam_args)
                            _short_circuit_4653 = glam_release!(_short_circuit_4653, glam_args)
                        else
                            _push_pull_condition_3172 = glam_release!(_push_pull_condition_3172, glam_args)
                            if _push_pull_condition_3173[]
                                _push_pull_condition_3173 = glam_release!(_push_pull_condition_3173, glam_args)
                                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_3091, 0), finch_size(_G_L_3098, 1), ))
                                (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_4343844c1cb64893978c41345431ee5b(_D_masked_3091, _G_L_3098, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(_G_L_3098, 1))
                                _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                            else
                                _push_pull_condition_3173 = glam_release!(_push_pull_condition_3173, glam_args)
                                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_masked_3091, 0), finch_size(__G_L_3098_T_3167, 0), ))
                                _short_circuit_4826 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_ef8686b9749f48d19a696e1c3e77ed70(_D_masked_3091, __G_L_3098_T_3167, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _short_circuit_4826, finch_size(_D_masked_3091, 0), finch_size(_D_masked_3091, 1), finch_size(__G_L_3098_T_3167, 0))
                                _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                                _short_circuit_4826 = glam_release!(_short_circuit_4826, glam_args)
                            end
                        end
                        _init_arg_3202 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _init_arg_3203 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _init_arg_3202, _init_arg_3203, _lo_3112, _start_3089, D, D_new, ) = kernel_ffd8c0e231424309be338514c9c51df4(_D_bucket_3090, D_new, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, _init_arg_3202, _init_arg_3203, finch_size(D_new, 0), finch_size(D_new, 1))
                        _init_arg_3202 = glam_release!(_init_arg_3202, glam_args)
                        _init_arg_3203 = glam_release!(_init_arg_3203, glam_args)
                        _changed_3200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _changed_3200, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_0bc2437d5f03458ab6ad7829c81befd7(__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _changed_3200)
                        while _changed_3200[]
                            _changed_3200 = glam_release!(_changed_3200, glam_args)
                            __D_bucket_3090_prev_3201 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                            _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                            _active_3121 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), ))
                            _push_pull_cost_3176 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _push_pull_cost_3177 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_3178 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_3090_prev_3201, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _active_3121, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _push_pull_condition_3178, _start_3089, D, D_new, ) = kernel_7f7511d916b94a6faa974f56f866d8a8(_D_bucket_3090, _lo_3112, _hi_3113, __D_masked_3091_prev_3120, __G_L_3098_T_3167, _G_L_3098, __G_L_3098_stored_3168, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, _G_H_3101, _bucket_3110, _delta_3088, _start_3089, D, D_new, __D_bucket_3090_prev_3201, _D_masked_3091, _active_3121, _push_pull_cost_3176, _push_pull_cost_3177, _push_pull_condition_3178, finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(__D_masked_3091_prev_3120, 0), finch_size(__D_masked_3091_prev_3120, 1), finch_size(_active_3121, 0), finch_size(_active_3121, 1))
                            _push_pull_cost_3176 = glam_release!(_push_pull_cost_3176, glam_args)
                            _push_pull_cost_3177 = glam_release!(_push_pull_cost_3177, glam_args)
                            if _push_pull_condition_3178[]
                                _push_pull_condition_3178 = glam_release!(_push_pull_condition_3178, glam_args)
                                _active_result_3133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3121, 0), finch_size(__G_L_3098_T_3167, 0), ))
                                _short_circuit_5014 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_bucket_3090_prev_3201, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _active_result_3133, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_bb71b18c099b4b1ab4d59e474169edde(_active_3121, __G_L_3098_T_3167, __D_bucket_3090_prev_3201, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_stored_3168, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _active_result_3133, _short_circuit_5014, finch_size(_active_3121, 0), finch_size(_active_3121, 1), finch_size(__G_L_3098_T_3167, 0))
                                _active_3121 = glam_release!(_active_3121, glam_args)
                                _short_circuit_5014 = glam_release!(_short_circuit_5014, glam_args)
                            else
                                _push_pull_condition_3178 = glam_release!(_push_pull_condition_3178, glam_args)
                                _active_result_3133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3121, 0), finch_size(_G_L_3098, 1), ))
                                (__D_bucket_3090_prev_3201, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _D_masked_3091, _G_H_3101, _G_L_3098, _active_result_3133, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_be381c102de94b9d9565dfaad643baa5(_active_3121, _G_L_3098, __D_bucket_3090_prev_3201, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _D_masked_3091, _G_H_3101, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, _active_result_3133, finch_size(_active_3121, 0), finch_size(_active_3121, 1), finch_size(_G_L_3098, 1))
                                _active_3121 = glam_release!(_active_3121, glam_args)
                            end
                            _D_new_new_3131 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3133, 0), finch_size(_active_result_3133, 1), ))
                            _D_new_merged_3132 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3133, 0), finch_size(_active_result_3133, 1), ))
                            _changed_3200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(D_new, glam_args)
                            (__D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_bucket_3090, _G_H_3101, _G_L_3098, _bucket_3110, _changed_3200, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, D_new, ) = kernel_0fc0ff1b6b644b51af77268152c4c414(_active_result_3133, _D_masked_3091, _G_L_3098, D_new, _D_bucket_3090, __D_bucket_3090_prev_3201, __D_masked_3091_prev_3120, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _G_H_3101, _bucket_3110, _delta_3088, _hi_3113, _lo_3112, _start_3089, D, _D_new_new_3131, _D_new_merged_3132, _changed_3200, finch_size(_active_result_3133, 0), finch_size(_active_result_3133, 1), finch_size(_D_masked_3091, 1), finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(_D_new_merged_3132, 0), finch_size(_D_new_merged_3132, 1))
                            __D_bucket_3090_prev_3201 = glam_release!(__D_bucket_3090_prev_3201, glam_args)
                            _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                            _D_new_new_3131 = glam_release!(_D_new_new_3131, glam_args)
                            _active_result_3133 = glam_release!(_active_result_3133, glam_args)
                        end
                        _changed_3200 = glam_release!(_changed_3200, glam_args)
                        break
                    end
                    _changed_3204 = glam_release!(_changed_3204, glam_args)
                    _D_masked_3091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_3123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _push_pull_cost_3181 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_3182 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_3183 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_masked_3091, _G_H_3101, _G_L_3098, _active_3123, _bucket_3110, _delta_3088, _push_pull_condition_3183, _start_3089, D, D_new, ) = kernel_04ccf9ff4a184101ac2bfc10adbe242f(D, _D_bucket_3090, _lo_3112, _hi_3113, __D_masked_3091_prev_3122, __G_H_3101_T_3179, _G_H_3101, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _G_L_3098, _bucket_3110, _delta_3088, _start_3089, D_new, _D_masked_3091, _active_3123, _push_pull_cost_3181, _push_pull_cost_3182, _push_pull_condition_3183, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_3090, 0), finch_size(_D_bucket_3090, 1), finch_size(__D_masked_3091_prev_3122, 0), finch_size(__D_masked_3091_prev_3122, 1), finch_size(_active_3123, 0), finch_size(_active_3123, 1))
                    _D_bucket_3090 = glam_release!(_D_bucket_3090, glam_args)
                    _hi_3113 = glam_release!(_hi_3113, glam_args)
                    _lo_3112 = glam_release!(_lo_3112, glam_args)
                    _push_pull_cost_3181 = glam_release!(_push_pull_cost_3181, glam_args)
                    _push_pull_cost_3182 = glam_release!(_push_pull_cost_3182, glam_args)
                    if _push_pull_condition_3183[]
                        _push_pull_condition_3183 = glam_release!(_push_pull_condition_3183, glam_args)
                        _active_result_3138 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3123, 0), finch_size(__G_H_3101_T_3179, 0), ))
                        _short_circuit_5236 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_masked_3091, _G_H_3101, _G_L_3098, _active_result_3138, _bucket_3110, _delta_3088, _start_3089, D, D_new, ) = kernel_92ee9404f8584d499bd3623ea9b69def(_active_3123, __G_H_3101_T_3179, __D_masked_3091_prev_3122, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_masked_3091, _G_H_3101, _G_L_3098, _bucket_3110, _delta_3088, _start_3089, D, D_new, _active_result_3138, _short_circuit_5236, finch_size(_active_3123, 0), finch_size(_active_3123, 1), finch_size(__G_H_3101_T_3179, 0))
                        _active_3123 = glam_release!(_active_3123, glam_args)
                        _short_circuit_5236 = glam_release!(_short_circuit_5236, glam_args)
                    else
                        _push_pull_condition_3183 = glam_release!(_push_pull_condition_3183, glam_args)
                        _active_result_3138 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_3123, 0), finch_size(_G_H_3101, 1), ))
                        (__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_masked_3091, _G_H_3101, _G_L_3098, _active_result_3138, _bucket_3110, _delta_3088, _start_3089, D, D_new, ) = kernel_01f064a66fc641eea31b5174d695aa17(_active_3123, _G_H_3101, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _D_masked_3091, _G_L_3098, _bucket_3110, _delta_3088, _start_3089, D, D_new, _active_result_3138, finch_size(_active_3123, 0), finch_size(_active_3123, 1), finch_size(_G_H_3101, 1))
                        _active_3123 = glam_release!(_active_3123, glam_args)
                    end
                    _D_new_new_3136 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3138, 0), finch_size(_active_result_3138, 1), ))
                    _D_new_merged_3137 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_result_3138, 0), finch_size(_active_result_3138, 1), ))
                    _remaining_3111 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_3114 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(D_new, glam_args)
                    (__D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _G_H_3101, _G_L_3098, _bucket_3110, _condition_3114, _delta_3088, _start_3089, D, D_new, ) = kernel_1ea44bb07682437f80c7f1d8c30ecae9(_active_result_3138, _D_masked_3091, _G_H_3101, D_new, D, _bucket_3110, _start_3089, _delta_3088, __D_masked_3091_prev_3122, __G_H_3101_T_3179, __G_H_3101_stored_3180, __G_L_3098_T_3167, __G_L_3098_stored_3168, _G_L_3098, _D_new_new_3136, _D_new_merged_3137, _remaining_3111, _condition_3114, finch_size(_active_result_3138, 0), finch_size(_active_result_3138, 1), finch_size(_D_masked_3091, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_new_merged_3137, 0), finch_size(_D_new_merged_3137, 1))
                    _D_masked_3091 = glam_release!(_D_masked_3091, glam_args)
                    _D_new_new_3136 = glam_release!(_D_new_new_3136, glam_args)
                    _active_result_3138 = glam_release!(_active_result_3138, glam_args)
                    _remaining_3111 = glam_release!(_remaining_3111, glam_args)
                end
                _condition_3114 = glam_release!(_condition_3114, glam_args)
                break
            end
            _condition_3114 = glam_release!(_condition_3114, glam_args)
            _G_H_3101 = glam_release!(_G_H_3101, glam_args)
            _G_L_3098 = glam_release!(_G_L_3098, glam_args)
            _bucket_3110 = glam_release!(_bucket_3110, glam_args)
            _delta_3088 = glam_release!(_delta_3088, glam_args)
            _start_3089 = glam_release!(_start_3089, glam_args)
        end
    else
        _condition_3117 = glam_release!(_condition_3117, glam_args)
        _init_arg_3214 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_3215 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_3214, _init_arg_3215, D, G, ) = kernel_37786596e14949a89f7423adc5a26bad(D, G, _init_arg_3214, _init_arg_3215)
        _init_arg_3214 = glam_release!(_init_arg_3214, glam_args)
        _init_arg_3215 = glam_release!(_init_arg_3215, glam_args)
        _changed_3212 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_3212, D, G, ) = kernel_055609e3d0c142e09fd2291bcc04f2f0(D, G, _changed_3212)
        while _changed_3212[]
            _changed_3212 = glam_release!(_changed_3212, glam_args)
            _D_prev_3124 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_3210 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_3211 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_prev_3124, _init_arg_3210, _init_arg_3211, D, D_new, G, ) = kernel_a66d2b19b0524aa6ac9f69000eede88a(D, G, _D_prev_3124, D_new, _init_arg_3210, _init_arg_3211, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _init_arg_3210 = glam_release!(_init_arg_3210, glam_args)
            _init_arg_3211 = glam_release!(_init_arg_3211, glam_args)
            _changed_3208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_3124, _changed_3208, D, D_new, G, ) = kernel_c04a9b65bddb4858910c55fba45cf393(_D_prev_3124, D, D_new, G, _changed_3208)
            while _changed_3208[]
                _changed_3208 = glam_release!(_changed_3208, glam_args)
                _D_prev_3209 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_3125 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_new_3146 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_merged_3147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_3208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_3124, _changed_3208, D, D_new, G, ) = kernel_bf847841c97247ce94f1d6b7355b6aa7(D, _D_prev_3124, G, D_new, _D_prev_3209, _active_3125, _D_new_new_3146, _D_new_merged_3147, _changed_3208, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_3124, 0), finch_size(_D_prev_3124, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_3125, 0), finch_size(_active_3125, 1), finch_size(_D_new_merged_3147, 0), finch_size(_D_new_merged_3147, 1))
                _D_new_new_3146 = glam_release!(_D_new_new_3146, glam_args)
                _D_prev_3209 = glam_release!(_D_prev_3209, glam_args)
                _active_3125 = glam_release!(_active_3125, glam_args)
            end
            _changed_3208 = glam_release!(_changed_3208, glam_args)
            break
        end
        _changed_3212 = glam_release!(_changed_3212, glam_args)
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
