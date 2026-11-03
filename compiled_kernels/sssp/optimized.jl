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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#0, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_beed8ed6ea1248469390ba55d1f7fb9d(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#28 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#29, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_b02f08c88d3d4ef5a9de573e13e87095(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#6 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#7 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#27, #delta#2, #start#3, D, G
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
    Finch.@finch_kernel function kernel_d88db3044bbe408186ad9891a6588cdb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17, #condition#21, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1c6d914db2b54b89acb0a3c6120dc4e6(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#137 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #delta#2, #hi#20, #init_arg#137, #lo#19, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_a3503a60f3f941e5a908e56d6aa48e73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v3[v18]
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v9,0)
        return v9,v4,v5,v1,v2,v8,v10,v7,v0,v3,v6
    end
end)

# block kernel 5
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#135 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #changed#135, #delta#2, #hi#20, #lo#19, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9f1c26f427484214b1113e5b464739da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#58 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#60 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#61 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#62 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#30, #D_bucket#4, #D_masked#5, #G_T#57, #G_degree#59, #bucket#17, #delta#2, #hi#20, #lo#19, #push_pull_condition#62, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_7eb667076d0f4906bb44babc2f36f7ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v23)
        v10 .= Inf
        for v25 = 1:v17
            v10[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v1[v25] >= v2[]),(v1[v25] < v3[])),v1[v25],Inf)
        end
        v11 .= Inf
        for v26 = 1:v23
            v11[v26] <<Finch.initwrite(Inf)>>= v10[v26]
        end
        v12 .= 0.0
        for v27 = 1:v23
            v12[] += ifelse(!isequal(v10[v27],Inf),v4[v27],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(finch_size(v10,0),finch_size(v6,0)) * (v12[] / max(min(finch_size(v10,0),finch_size(v6,0)),1)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v11,v0,v10,v5,v4,v7,v8,v3,v2,v15,v9,v1,v6
    end
end)

# block kernel 7
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#392 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#5_prev#30, #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c449500ff73e41279700d115b08fe6e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        for v24 = 1:v15
            v13 .= Inf
            for v25 = 1:v14
                v13[] <<min>>= (v0[v25] + v1[v25,v24])
            end
            v12[v24] <<min>>= v13[]
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v9,v10,v12,v11
    end
end)

# block kernel 8
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#5_prev#30, #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_665300149e884576933ef24870cb7507(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= Inf
        for v23 = 1:v13
            if !isequal(v0[v23],Inf)
                for v24 = 1:v15
                    v12[v24] <<min>>= (v0[v23] + v1[v24,v23])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 9
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#134 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#5_prev#30, #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #delta#2, #hi#20, #init_arg#134, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
    Finch.@finch_kernel function kernel_54f95e2be0d4418cabbb538a05e165fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        for v22 = 1:v14
            v0[v22] <<min>>= v1[v22]
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v3,v4,v5,v6,v7,v12,v8,v9,v10,v1,v11
    end
end)

# block kernel 10
# arguments: ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#132 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#30, #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #changed#132, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ee03429f7c9f4af3887dbd164eee89cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_masked#5, #G_T#57, #G_degree#59, #active#31, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v16 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_96ba9d657baf4e37a0bf1e3c38d99a3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v26)
        v12 .= Inf
        for v27 = 1:v15
            v12[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        v13 .= Inf
        for v28 = 1:v15
            v13[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v28] >= v1[]),(v0[v28] < v2[])),v0[v28],Inf)
        end
        v14 .= Inf
        for v29 = 1:v16
            if !isequal(ifelse(!isequal(v3[v29],v13[v29]),0,Inf),Inf)
                v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v29],v13[v29]),0,Inf)
            end
        end
        for v30 = 1:v26
            if !isequal(v14[v30],Inf)
                v3[v30] := v13[v30]
            end
        end
        return v12,v3,v0,v13,v4,v5,v14,v6,v7,v2,v1,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: #active#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#31_stored#64 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#65 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#67 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#68 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#69 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_masked#5, #G_T#57, #G_degree#59, #active#31, #bucket#17, #delta#2, #hi#20, #lo#19, #push_pull_condition#69, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
    Finch.@finch_kernel function kernel_6c4a64e81d3b4e43a88c430467b2c22c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        for v32 = 1:v20
            v16[] += ifelse(!isequal(v0[v32],Inf),v1[v32],0.0)
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v16[] / max(min(v3[],finch_size(v4,0)),1)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v5,v6,v7,v8,v2,v1,v0,v9,v10,v11,v12,v19,v13,v14,v15,v4
    end
end)

# block kernel 13
# arguments: #active#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#641 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_masked#5, #G_T#57, #G_degree#59, #active_result#40, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_c067bf24f1784baf9955d018bf396224(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        for v30 = 1:v18
            v16 .= Inf
            for v31 = 1:v17
                v16[] <<min>>= (v0[Finch.follow(v31)] + v1[v31,v30])
            end
            if !isequal(v16[],Inf)
                v15[v30] <<min>>= v16[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: #active#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_masked#5, #G_T#57, #G_degree#59, #active_result#40, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_70907e8386a24bd09709e0ac0245cb2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v29 = 1:v16
            if !isequal(v0[v29],Inf)
                for v30 = 1:v18
                    if !isequal((v0[v29] + v1[v30,v29]),Inf)
                        v15[v30] <<min>>= (v0[v29] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 15
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#40_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#74 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#75 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#76 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_masked#5, #G_T#57, #G_degree#59, #active_result#40, #bucket#17, #delta#2, #hi#20, #lo#19, #push_pull_condition#76, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
    Finch.@finch_kernel function kernel_e33407a3b3bd488a85f86969d458075a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        for v32 = 1:v20
            v16[] += ifelse(!isequal(v0[v32],Inf),v1[v32],0.0)
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(v2[],(v16[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v5,v6,v7,v0,v3,v1,v8,v9,v10,v11,v12,v19,v13,v14,v15,v4
    end
end)

# block kernel 16
# arguments: #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#38 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#791 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_new_new#38, #G_T#57, #G_degree#59, #active_result#40, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f4c356dac536406b93d9c9ae096392d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                v16 .= Inf
                for v31 = 1:v18
                    v16[] <<min>>= (ifelse(!isequal(v0[v30],Inf),0,Inf) + v1[v31] + v2[v31,v30])
                end
                v15[v30] <<min>>= v16[]
            end
        end
        return v3,v4,v5,v15,v2,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 17
# arguments: #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#38 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#133, ##D_masked#5_prev#30, #D_bucket#4, #D_new_new#38, #G_T#57, #G_degree#59, #active_result#40, #bucket#17, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d5dfc428e4334bffbb8c14b5dd3fd70f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v29 = 1:v17
            if !isequal(v1[v29],Inf)
                for v30 = 1:v16
                    v15[v30] <<min>>= (ifelse(!isequal(v0[Finch.follow(v30)],Inf),0,Inf) + v1[v29] + v2[v30,v29])
                end
            end
        end
        return v3,v4,v5,v15,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

# block kernel 18
# arguments: #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#38 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#4_prev#133 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#39 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#132 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#30, #D_bucket#4, #G_T#57, #G_degree#59, #bucket#17, #changed#132, #delta#2, #hi#20, #lo#19, #start#3, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v20 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_de8b292658534c21a1eb20e3d0c0ee1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v29)
        v15 .= Inf
        for v30 = 1:v17
            v15[v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30],Inf),v1[v30],v2[v30])
        end
        for v31 = 1:v29
            v3[v31] <<min>>= v15[v31]
        end
        v16 .= false
        for v32 = 1:v20
            v16[] |= !isequal(v3[v32],v4[v32])
        end
        return v5,v3,v6,v7,v8,v16,v9,v10,v11,v12,v13,v15,v14
    end
end)

# block kernel 19
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#57 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#57, #G_degree#59, #bucket#17, #condition#21, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_ce3020bb950e4af5b846f217544d8481(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v17 = 1:v11
            v0[v17] <<min>>= v1[v17]
        end
        v2[] += 1
        v8 .= 0
        for v18 = 1:v10
            v8[] += Finch.and((v0[v18] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v18],Inf))
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v5,v6,v2,v9,v4,v3,v0,v7
    end
end)

# block kernel 20
# arguments: #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#23 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13, #G_L#10, #bucket#22, #condition#26, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_efc39af83b594d8ca93e1ef4330fd204(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 21
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#143 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #init_arg#143, #lo#24, #start#3, D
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
        v10 = 1
    Finch.@finch_kernel function kernel_97045ce61af048369a7d1aabb31bddee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v10
            v8[v16] <<Finch.initwrite(Inf)>>= v3[v16]
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v8,v4,v5,v1,v2,v7,v9,v6,v0,v3
    end
end)

# block kernel 22
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #changed#141, #delta#2, #hi#25, #lo#24, #start#3, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2ec636f065d41cda9f6e578f72b750d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 23
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#5_prev#32, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_b01c3205889b4cd1b88c9c1cd5489f75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v14,v17,v18)
        v9 .= Inf
        for v19 = 1:v12
            v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v1[v19] >= v2[]),(v1[v19] < v3[])),v1[v19],Inf)
        end
        v10 .= Inf
        for v20 = 1:v17
            if !isequal(v9[v20],Inf)
                for v21 = 1:v14
                    v10[v21] <<min>>= (v9[v20] + v4[v21,v20])
                end
            end
        end
        for v22 = 1:v18
            v0[v22] <<min>>= v10[v22]
        end
        return v9,v0,v5,v4,v6,v7,v3,v2,v8,v1,v10
    end
end)

# block kernel 24
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#140 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #init_arg#140, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a35d82864bbc4bb3bdf9a2d53e7a85a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v13,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#138 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #changed#138, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_605d00e31017414f983eaa94ad4bfe4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 26
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active#33, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v17 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_783d9a0f56f146938d3d16f8e44241c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v29)
        v13 .= Inf
        for v30 = 1:v16
            v13[v30] <<Finch.initwrite(Inf)>>= v0[v30]
        end
        v14 .= Inf
        for v31 = 1:v16
            v14[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31] >= v1[]),(v0[v31] < v2[])),v0[v31],Inf)
        end
        v15 .= Inf
        for v32 = 1:v17
            if !isequal(ifelse(!isequal(v3[v32],v14[v32]),0,Inf),Inf)
                v15[v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v32],v14[v32]),0,Inf)
            end
        end
        for v33 = 1:v29
            if !isequal(v15[v33],Inf)
                v3[v33] := v14[v33]
            end
        end
        return v13,v3,v4,v5,v0,v14,v6,v7,v15,v8,v9,v2,v1,v10,v11,v12
    end
end)

# block kernel 27
# arguments: #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#33_stored#78 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#79 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#81 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#82 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#83 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active#33, #bucket#22, #delta#2, #hi#25, #lo#24, #push_pull_condition#83, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
    Finch.@finch_kernel function kernel_2d494e76a6f4462fa89982b114e3cad8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        for v35 = 1:v21
            v17[] += ifelse(!isequal(v0[v35],Inf),v1[v35],0.0)
        end
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v17[] / max(min(v3[],finch_size(v4,0)),1)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v5,v6,v2,v1,v7,v8,v9,v4,v0,v10,v11,v12,v13,v20,v14,v15,v16
    end
end)

# block kernel 28
# arguments: #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1250 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active_result#51, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_11bac2cd1cdd40a9aa079e96ccd59c14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v33 = 1:v19
            v17 .= Inf
            for v34 = 1:v18
                v17[] <<min>>= (v0[Finch.follow(v34)] + v1[v34,v33])
            end
            if !isequal(v17[],Inf)
                v16[v33] <<min>>= v17[]
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 29
# arguments: #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active_result#51, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_9b36791ff92b4817b2edbef8e39017b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= Inf
        for v32 = 1:v17
            if !isequal(v0[v32],Inf)
                for v33 = 1:v19
                    if !isequal((v0[v32] + v1[v33,v32]),Inf)
                        v16[v33] <<min>>= (v0[v32] + v1[v33,v32])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 30
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#51_stored#85 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#86 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#88 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#90 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active_result#51, #bucket#22, #delta#2, #hi#25, #lo#24, #push_pull_condition#90, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
    Finch.@finch_kernel function kernel_d961445a64134407b4b04ddf8bed47a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        for v35 = 1:v21
            v17[] += ifelse(!isequal(v0[v35],Inf),v1[v35],0.0)
        end
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(v2[],(v17[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v5,v6,v3,v1,v7,v0,v8,v4,v9,v10,v11,v12,v13,v20,v14,v15,v16
    end
end)

# block kernel 31
# arguments: #active_result#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1412 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_new_new#49, #G_H#13, #G_L#10, #active_result#51, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_452465404c8b42a6a805a51c65777056(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v33 = 1:v18
            if !isequal(v0[v33],Inf)
                v17 .= Inf
                for v34 = 1:v19
                    v17[] <<min>>= (ifelse(!isequal(v0[v33],Inf),0,Inf) + v1[v34] + v2[v34,v33])
                end
                v16[v33] <<min>>= v17[]
            end
        end
        return v3,v4,v2,v5,v6,v16,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 32
# arguments: #active_result#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#139, ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #D_new_new#49, #G_H#13, #G_L#10, #active_result#51, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d6630e6709964e73a2bdfaf8f4b866ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v32 = 1:v18
            if !isequal(v1[v32],Inf)
                for v33 = 1:v17
                    v16[v33] <<min>>= (ifelse(!isequal(v0[Finch.follow(v33)],Inf),0,Inf) + v1[v32] + v2[v33,v32])
                end
            end
        end
        return v3,v4,v5,v6,v7,v16,v8,v2,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 33
# arguments: #active_result#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#4_prev#139 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#77 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#80 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_merged#50 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#138 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#32, ##G_L#10_T#77, ##G_L#10_degree#80, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #changed#138, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v21 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_3e626469fb0b459db25b9f49fe0bc2e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21,v32)
        v16 .= Inf
        for v33 = 1:v18
            v16[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],Inf),v1[v33],v2[v33])
        end
        for v34 = 1:v32
            v3[v34] <<min>>= v16[v34]
        end
        v17 .= false
        for v35 = 1:v21
            v17[] |= !isequal(v3[v35],v4[v35])
        end
        return v5,v6,v7,v3,v8,v9,v10,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#23 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#34, #G_H#13, #G_L#10, #bucket#22, #condition#26, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_b9416cea460c4e35a9fcf89d1a963bbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v19,v20)
        for v21 = 1:v14
            v0[v21] <<min>>= v1[v21]
        end
        v9 .= Inf
        for v22 = 1:v13
            v9[v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v22] >= v2[]),(v0[v22] < v3[])),v0[v22],Inf)
        end
        v10 .= Inf
        for v23 = 1:v19
            if !isequal(v9[v23],Inf)
                for v24 = 1:v16
                    v10[v24] <<min>>= (v9[v23] + v4[v24,v23])
                end
            end
        end
        for v25 = 1:v20
            v0[v25] <<min>>= v10[v25]
        end
        v5[] += 1
        v11 .= 0
        for v26 = 1:v13
            v11[] += Finch.and((v0[v26] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v26],Inf))
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v4,v8,v5,v12,v7,v6,v0,v10
    end
end)

# block kernel 35
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#149 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #init_arg#149, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
    Finch.@finch_kernel function kernel_3d0d24a877f34a459bb67917364db4d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v30 = 1:v16
            v14[v30] <<Finch.initwrite(Inf)>>= v3[v30]
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v14,0)
        return v4,v5,v6,v7,v8,v14,v9,v10,v1,v2,v13,v15,v12,v0,v3,v11
    end
end)

# block kernel 36
# arguments: ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#147 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #changed#147, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1082552e8c764bfca591a746f3d8ca89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 37
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#92 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#94 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#95 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#96 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #lo#24, #push_pull_condition#96, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_a3f6fb22463246beae8a86ad942a3536(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v33)
        v14 .= Inf
        for v35 = 1:v21
            v14[v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v1[v35] >= v2[]),(v1[v35] < v3[])),v1[v35],Inf)
        end
        v15 .= Inf
        for v36 = 1:v33
            v15[v36] <<Finch.initwrite(Inf)>>= v14[v36]
        end
        v16 .= 0.0
        for v37 = 1:v33
            v16[] += ifelse(!isequal(v14[v37],Inf),v4[v37],0.0)
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (min(finch_size(v14,0),finch_size(v6,0)) * (v16[] / max(min(finch_size(v14,0),finch_size(v6,0)),1)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v15,v7,v8,v9,v5,v4,v0,v14,v10,v6,v11,v12,v3,v2,v19,v13,v1
    end
end)

# block kernel 38
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1776 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e113677055c942c997173f4b8a72e2d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v34 = 1:v19
            v17 .= Inf
            for v35 = 1:v18
                v17[] <<min>>= (v0[v35] + v1[v35,v34])
            end
            v16[v34] <<min>>= v17[]
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 39
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ae7b7c6c62904ef3a34191ba04718509(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= Inf
        for v33 = 1:v17
            if !isequal(v0[v33],Inf)
                for v34 = 1:v19
                    v16[v34] <<min>>= (v0[v33] + v1[v34,v33])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 40
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#146 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #delta#2, #hi#25, #init_arg#146, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_532821e0a92e42cc936335ac4580c979(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v32 = 1:v18
            v0[v32] <<min>>= v1[v32]
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v16,v13,v14,v15,v1
    end
end)

# block kernel 41
# arguments: ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#144 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #changed#144, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a89783a4d9d4483e9844ee9362b8b721(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 42
# arguments: #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active#33, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
        v20 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_c966c4f8052346d38dc494b559811612(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v36)
        v16 .= Inf
        for v37 = 1:v19
            v16[v37] <<Finch.initwrite(Inf)>>= v0[v37]
        end
        v17 .= Inf
        for v38 = 1:v19
            v17[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v38] >= v1[]),(v0[v38] < v2[])),v0[v38],Inf)
        end
        v18 .= Inf
        for v39 = 1:v20
            if !isequal(ifelse(!isequal(v3[v39],v17[v39]),0,Inf),Inf)
                v18[v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v39],v17[v39]),0,Inf)
            end
        end
        for v40 = 1:v36
            if !isequal(v18[v40],Inf)
                v3[v40] := v17[v40]
            end
        end
        return v16,v3,v4,v5,v6,v7,v8,v0,v17,v9,v10,v18,v11,v12,v2,v1,v13,v14,v15
    end
end)

# block kernel 43
# arguments: #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#33_stored#98 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#99 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#101 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active#33, #bucket#22, #delta#2, #hi#25, #lo#24, #push_pull_condition#103, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
    Finch.@finch_kernel function kernel_b8bd3aa5bb6648f6b871c6f611a79358(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= 0.0
        for v42 = 1:v24
            v20[] += ifelse(!isequal(v0[v42],Inf),v1[v42],0.0)
        end
        v21 .= 0
        v21[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v20[] / max(min(v3[],finch_size(v4,0)),1)))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v5,v6,v7,v8,v9,v2,v1,v10,v11,v12,v4,v0,v13,v14,v15,v16,v23,v17,v18,v19
    end
end)

# block kernel 44
# arguments: #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2109 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active_result#44, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_c19e77c4b0c1411dbfcec5c107f6dced(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= Inf
        for v40 = 1:v22
            v20 .= Inf
            for v41 = 1:v21
                v20[] <<min>>= (v0[Finch.follow(v41)] + v1[v41,v40])
            end
            if !isequal(v20[],Inf)
                v19[v40] <<min>>= v20[]
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v19,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 45
# arguments: #active#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active_result#44, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_b847f1fada80448b921f1686794fd909(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= Inf
        for v39 = 1:v20
            if !isequal(v0[v39],Inf)
                for v40 = 1:v22
                    if !isequal((v0[v39] + v1[v40,v39]),Inf)
                        v19[v40] <<min>>= (v0[v39] + v1[v40,v39])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v19,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 46
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#44_stored#105 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#108 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_masked#5, #G_H#13, #G_L#10, #active_result#44, #bucket#22, #delta#2, #hi#25, #lo#24, #push_pull_condition#110, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
    Finch.@finch_kernel function kernel_58ae787e7c90406ba467ad4ae5c1d06a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v20 .= 0.0
        for v42 = 1:v24
            v20[] += ifelse(!isequal(v0[v42],Inf),v1[v42],0.0)
        end
        v21 .= 0
        v21[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(v2[],(v20[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v5,v6,v7,v8,v9,v3,v1,v10,v0,v11,v4,v12,v13,v14,v15,v16,v23,v17,v18,v19
    end
end)

# block kernel 47
# arguments: #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#42 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2301 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_new_new#42, #G_H#13, #G_L#10, #active_result#44, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_259ec4b0ef784f79a0ff9429c81d2467(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= Inf
        for v40 = 1:v21
            if !isequal(v0[v40],Inf)
                v20 .= Inf
                for v41 = 1:v22
                    v20[] <<min>>= (ifelse(!isequal(v0[v40],Inf),0,Inf) + v1[v41] + v2[v41,v40])
                end
                v19[v40] <<min>>= v20[]
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v19,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 48
# arguments: #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#42 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#4_prev#145, ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #D_new_new#42, #G_H#13, #G_L#10, #active_result#44, #bucket#22, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b543a234df9d4460aa1407eb2bbc6126(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= Inf
        for v39 = 1:v21
            if !isequal(v1[v39],Inf)
                for v40 = 1:v20
                    v19[v40] <<min>>= (ifelse(!isequal(v0[Finch.follow(v40)],Inf),0,Inf) + v1[v39] + v2[v40,v39])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v19,v11,v2,v0,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 49
# arguments: #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#42 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#4_prev#145 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#32 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_merged#43 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#144 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#32, ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_bucket#4, #G_H#13, #G_L#10, #bucket#22, #changed#144, #delta#2, #hi#25, #lo#24, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v24 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_70b008ea64b44114a9b1289ebda3b42c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v39)
        v19 .= Inf
        for v40 = 1:v21
            v19[v40] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40],Inf),v1[v40],v2[v40])
        end
        for v41 = 1:v39
            v3[v41] <<min>>= v19[v41]
        end
        v20 .= false
        for v42 = 1:v24
            v20[] |= !isequal(v3[v42],v4[v42])
        end
        return v5,v6,v7,v8,v9,v10,v3,v11,v12,v13,v20,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#4 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_masked#5, #G_H#13, #G_L#10, #active#35, #bucket#22, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
        v19 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_9d29b55485b441ebaf3752690103ebe8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v32)
        for v33 = 1:v18
            v0[v33] <<min>>= v1[v33]
        end
        v15 .= Inf
        for v34 = 1:v17
            v15[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v34] >= v2[]),(v0[v34] < v3[])),v0[v34],Inf)
        end
        v16 .= Inf
        for v35 = 1:v19
            if !isequal(ifelse(!isequal(v4[v35],v15[v35]),0,Inf),Inf)
                v16[v35] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v4[v35],v15[v35]),0,Inf)
            end
        end
        for v36 = 1:v32
            if !isequal(v16[v36],Inf)
                v4[v36] := v15[v36]
            end
        end
        return v4,v5,v6,v7,v8,v15,v9,v10,v16,v11,v12,v13,v0,v14
    end
end)

# block kernel 51
# arguments: #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#35_stored#112 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#115 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#117 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_masked#5, #G_H#13, #G_L#10, #active#35, #bucket#22, #delta#2, #push_pull_condition#117, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
    Finch.@finch_kernel function kernel_2147446a4230426cade5e72d839a6863(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= 0.0
        for v34 = 1:v19
            v15[] += ifelse(!isequal(v0[v34],Inf),v1[v34],0.0)
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v15[] / max(min(v3[],finch_size(v4,0)),1)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v5,v2,v1,v6,v7,v8,v4,v9,v0,v10,v11,v18,v12,v13,v14
    end
end)

# block kernel 52
# arguments: #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2544 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_masked#5, #G_H#13, #G_L#10, #active_result#48, #bucket#22, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_a4150dc0c0c941fa8f59705104a1d292(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v32 = 1:v17
            v15 .= Inf
            for v33 = 1:v16
                v15[] <<min>>= (v0[Finch.follow(v33)] + v1[v33,v32])
            end
            if !isequal(v15[],Inf)
                v14[v32] <<min>>= v15[]
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v14,v9,v10,v11,v12,v13
    end
end)

# block kernel 53
# arguments: #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_masked#5, #G_H#13, #G_L#10, #active_result#48, #bucket#22, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3d2013eee4ad4118be86f9576916431b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v31 = 1:v15
            if !isequal(v0[v31],Inf)
                for v32 = 1:v17
                    if !isequal((v0[v31] + v1[v32,v31]),Inf)
                        v14[v32] <<min>>= (v0[v31] + v1[v32,v31])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v14,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#48_stored#119 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#122 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#124 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_masked#5, #G_H#13, #G_L#10, #active_result#48, #bucket#22, #delta#2, #push_pull_condition#124, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
    Finch.@finch_kernel function kernel_ef7c5679795d4faa8b31934fc000fb02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= 0.0
        for v34 = 1:v19
            v15[] += ifelse(!isequal(v0[v34],Inf),v1[v34],0.0)
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(v2[],(v15[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v5,v3,v1,v6,v7,v0,v4,v8,v9,v10,v11,v18,v12,v13,v14
    end
end)

# block kernel 55
# arguments: #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#46 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2697 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_new_new#46, #G_H#13, #G_L#10, #active_result#48, #bucket#22, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_4ea5bed2084e4eb0ac441715316e3783(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v32 = 1:v16
            if !isequal(v0[v32],Inf)
                v15 .= Inf
                for v33 = 1:v17
                    v15[] <<min>>= (ifelse(!isequal(v0[v32],Inf),0,Inf) + v1[v33] + v2[v33,v32])
                end
                v14[v32] <<min>>= v15[]
            end
        end
        return v3,v2,v4,v5,v6,v14,v7,v8,v0,v9,v10,v11,v12,v13
    end
end)

# block kernel 56
# arguments: #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#46 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #D_new_new#46, #G_H#13, #G_L#10, #active_result#48, #bucket#22, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_1c12dcb15c1246a3a094d6788651197f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v31 = 1:v16
            if !isequal(v1[v31],Inf)
                for v32 = 1:v15
                    v14[v32] <<min>>= (ifelse(!isequal(v0[Finch.follow(v32)],Inf),0,Inf) + v1[v31] + v2[v32,v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v14,v2,v8,v0,v9,v10,v11,v12,v13
    end
end)

# block kernel 57
# arguments: #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#46 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#5_prev#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#114 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#91 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#23 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#5_prev#34, ##G_H#13_T#111, ##G_H#13_degree#114, ##G_L#10_T#91, ##G_L#10_degree#93, #G_H#13, #G_L#10, #bucket#22, #condition#26, #delta#2, #start#3, D, D_new
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v20 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_d41700be30c349a2a9ab2ed611a38bec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v32)
        v14 .= Inf
        for v33 = 1:v17
            v14[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],Inf),v1[v33],v2[v33])
        end
        for v34 = 1:v32
            v3[v34] <<min>>= v14[v34]
        end
        v4[] += 1
        v15 .= 0
        for v35 = 1:v20
            v15[] += Finch.and((v3[v35] >= (v5[] + (v4[] * v6[]))),!isequal(v3[v35],Inf))
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v8,v9,v10,v11,v12,v13,v4,v16,v6,v5,v3,v14
    end
end)

# block kernel 58
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#155 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#155, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5caa5b50cd4e46138b53067dbf174abd(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 59
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#153, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0eed68953cd1498eac3642a458252847(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#36, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_fa2dded4a5b34f6e9ef8515a96373162(v0,v1,v2,v3,v4,v6,v8)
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
        return v2,v0,v3,v1
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#152 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#36, #G_T#125, #G_degree#128, #init_arg#152, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b9850cc953b94efcbb82cbe6f16303b3(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v0,v4,v5
    end
end)

# block kernel 62
# arguments: #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#150 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#36, #G_T#125, #G_degree#128, #changed#150, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_061d06fb631d4f2893bee0219b0d9fa2(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#151, #D_prev#36, #G_T#125, #G_degree#128, #active#37, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
        v9 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_71a0aaabf4354d0a920c26102458861d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v17)
        v6 .= Inf
        for v18 = 1:v8
            v6[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v7 .= Inf
        for v19 = 1:v9
            if !isequal(ifelse(!isequal(v1[v19],v0[v19]),0,Inf),Inf)
                v7[v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v19],v0[v19]),0,Inf)
            end
        end
        for v20 = 1:v17
            if !isequal(v7[v20],Inf)
                v1[v20] := v0[v20]
            end
        end
        return v6,v1,v2,v3,v7,v0,v4,v5
    end
end)

# block kernel 64
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37_stored#126 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#129 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#131 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#151, #D_prev#36, #G_T#125, #G_degree#128, #active#37, #push_pull_condition#131, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_934eddb321c948508e91fb3ac8f3e960(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= 0.0
        for v23 = 1:v13
            v9[] += ifelse(Finch.and(!isequal(ifelse(!isequal(v0[v23],Inf),0,Inf),Inf),!isequal(v1[v23],Inf)),v2[v23],0.0)
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v3,0)
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (min(min(v4[],finch_size(v1,0)),finch_size(v5,0)) * (v9[] / max(min(min(v4[],finch_size(v1,0)),finch_size(v5,0)),1)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v6,v7,v3,v2,v0,v12,v1,v8,v5
    end
end)

# block kernel 65
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#54 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2985 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_new_new#54, #D_prev#151, #D_prev#36, #G_T#125, #G_degree#128, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.ShortCircuitScalar{Inf, Float64}()
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_075bbfa7474446559c5e29523c6d5021(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v21 = 1:v12
            v9 .= Inf
            for v22 = 1:v10
                v9[] <<min>>= (ifelse(!isequal(v0[Finch.follow(v22)],Inf),0,Inf) + v1[v22] + v2[v22,v21])
            end
            v8[v21] <<min>>= v9[]
        end
        return v8,v3,v4,v2,v5,v1,v6,v7
    end
end)

# block kernel 66
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#54 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_new_new#54, #D_prev#151, #D_prev#36, #G_T#125, #G_degree#128, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_da7e81d03bc8410186a09fa70b0cf9cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
        v8 .= Inf
        for v20 = 1:v9
            if !isequal(v0[v20],Inf)
                if !isequal(v1[v20],Inf)
                    for v21 = 1:v12
                        v8[v21] <<min>>= (ifelse(!isequal(v0[v20],Inf),0,Inf) + v1[v20] + v2[v21,v20])
                    end
                end
            end
        end
        return v8,v3,v4,v5,v6,v1,v7,v2
    end
end)

# block kernel 67
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#54 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#125 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#128 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#55 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#150 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#36, #G_T#125, #G_degree#128, #changed#150, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v12 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0f890538ae0b42fd9228a446f7ca4ce3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v20)
        v8 .= Inf
        for v21 = 1:v10
            v8[v21] <<Finch.initwrite(Inf)>>= min(v0[v21],v1[v21])
        end
        for v22 = 1:v20
            v2[v22] <<min>>= v8[v22]
        end
        v9 .= false
        for v23 = 1:v12
            v9[] |= !isequal(v2[v23],v3[v23])
        end
        return v4,v5,v6,v9,v2,v8,v7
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
    local _init_arg_0, D, _ok_28, _condition_29, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_27, _bucket_17, _remaining_18, _condition_21, _G_T_57, _G_degree_59, _lo_19, _hi_20, _D_bucket_4, _init_arg_137, _changed_135, _D_masked_5, __D_masked_5_prev_30, _push_pull_degree_sum_58, _push_pull_cost_60, _push_pull_cost_61, _push_pull_condition_62, D_new, _short_circuit_392, _init_arg_134, _changed_132, __D_bucket_4_prev_133, _active_31, __active_31_stored_64, _push_pull_degree_sum_65, _push_pull_cost_67, _push_pull_cost_68, _push_pull_condition_69, _active_result_40, _short_circuit_641, __active_result_40_stored_71, _push_pull_degree_sum_72, _push_pull_cost_74, _push_pull_cost_75, _push_pull_condition_76, _D_new_new_38, _short_circuit_791, _D_new_merged_39, _G_L_10, _G_H_13, _bucket_22, _remaining_23, _condition_26, _lo_24, _hi_25, _init_arg_143, _changed_141, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _init_arg_140, _changed_138, __D_bucket_4_prev_139, _active_33, __active_33_stored_78, _push_pull_degree_sum_79, _push_pull_cost_81, _push_pull_cost_82, _push_pull_condition_83, _active_result_51, _short_circuit_1250, __active_result_51_stored_85, _push_pull_degree_sum_86, _push_pull_cost_88, _push_pull_cost_89, _push_pull_condition_90, _D_new_new_49, _short_circuit_1412, _D_new_merged_50, __D_masked_5_prev_34, __G_L_10_T_91, __G_L_10_degree_93, __G_H_13_T_111, __G_H_13_degree_114, _init_arg_149, _changed_147, _push_pull_degree_sum_92, _push_pull_cost_94, _push_pull_cost_95, _push_pull_condition_96, _short_circuit_1776, _init_arg_146, _changed_144, __D_bucket_4_prev_145, __active_33_stored_98, _push_pull_degree_sum_99, _push_pull_cost_101, _push_pull_cost_102, _push_pull_condition_103, _active_result_44, _short_circuit_2109, __active_result_44_stored_105, _push_pull_degree_sum_106, _push_pull_cost_108, _push_pull_cost_109, _push_pull_condition_110, _D_new_new_42, _short_circuit_2301, _D_new_merged_43, _active_35, __active_35_stored_112, _push_pull_degree_sum_113, _push_pull_cost_115, _push_pull_cost_116, _push_pull_condition_117, _active_result_48, _short_circuit_2544, __active_result_48_stored_119, _push_pull_degree_sum_120, _push_pull_cost_122, _push_pull_cost_123, _push_pull_condition_124, _D_new_new_46, _short_circuit_2697, _D_new_merged_47, _init_arg_155, _changed_153, _D_prev_36, _G_T_125, _G_degree_128, _init_arg_152, _changed_150, _D_prev_151, _active_37, __active_37_stored_126, _push_pull_degree_sum_127, _push_pull_cost_129, _push_pull_cost_130, _push_pull_condition_131, _D_new_new_54, _short_circuit_2985, _D_new_merged_55
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_beed8ed6ea1248469390ba55d1f7fb9d(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _ok_28 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_29, D, G, ) = kernel_b02f08c88d3d4ef5a9de573e13e87095(D, source, G, _ok_28, _condition_29, finch_size(G, 0), finch_size(G, 1))
    _ok_28 = glam_release!(_ok_28, glam_args)
    if _condition_29[]
        _condition_29 = glam_release!(_condition_29, glam_args)
        _total_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_27 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_27, _delta_2, _start_3, D, G, ) = kernel_d88db3044bbe408186ad9891a6588cdb(G, D, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_27, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_7 = glam_release!(_count_7, glam_args)
        _ok_16 = glam_release!(_ok_16, glam_args)
        _total_6 = glam_release!(_total_6, glam_args)
        if _condition_27[]
            _condition_27 = glam_release!(_condition_27, glam_args)
            _bucket_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_21 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_17, _condition_21, _delta_2, _start_3, D, G, ) = kernel_1c6d914db2b54b89acb0a3c6120dc4e6(_delta_2, _start_3, D, G, _bucket_17, _remaining_18, _condition_21)
            _remaining_18 = glam_release!(_remaining_18, glam_args)
            _G_T_57 = glam_transpose(G)
            _G_degree_59 = glam_out_degree(G)
            while _condition_21[]
                _condition_21 = glam_release!(_condition_21, glam_args)
                _lo_19 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_137 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _init_arg_137, _lo_19, _start_3, D, G, ) = kernel_a3503a60f3f941e5a908e56d6aa48e73(_start_3, _bucket_17, _delta_2, D, _G_T_57, _G_degree_59, G, _lo_19, _hi_20, _D_bucket_4, _init_arg_137, finch_size(D, 0))
                _init_arg_137 = glam_release!(_init_arg_137, glam_args)
                _changed_135 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _changed_135, _delta_2, _hi_20, _lo_19, _start_3, D, G, ) = kernel_9f1c26f427484214b1113e5b464739da(_D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, G, _changed_135)
                while _changed_135[]
                    _changed_135 = glam_release!(_changed_135, glam_args)
                    _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __D_masked_5_prev_30 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _push_pull_degree_sum_58 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_60 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_61 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_62 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _push_pull_condition_62, _start_3, D, G, ) = kernel_7eb667076d0f4906bb44babc2f36f7ef(_D_bucket_4, D, _lo_19, _hi_20, _G_degree_59, _G_T_57, G, _bucket_17, _delta_2, _start_3, _D_masked_5, __D_masked_5_prev_30, _push_pull_degree_sum_58, _push_pull_cost_60, _push_pull_cost_61, _push_pull_condition_62, finch_size(D, 0), finch_size(_D_masked_5, 0))
                    _push_pull_cost_60 = glam_release!(_push_pull_cost_60, glam_args)
                    _push_pull_cost_61 = glam_release!(_push_pull_cost_61, glam_args)
                    _push_pull_degree_sum_58 = glam_release!(_push_pull_degree_sum_58, glam_args)
                    if _push_pull_condition_62[]
                        _push_pull_condition_62 = glam_release!(_push_pull_condition_62, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_57, 0), ))
                        _short_circuit_392 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_c449500ff73e41279700d115b08fe6e2(_D_masked_5, _G_T_57, __D_masked_5_prev_30, _D_bucket_4, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, G, D_new, _short_circuit_392, finch_size(_D_masked_5, 0), finch_size(_G_T_57, 0))
                        _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                        _short_circuit_392 = glam_release!(_short_circuit_392, glam_args)
                    else
                        _push_pull_condition_62 = glam_release!(_push_pull_condition_62, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_665300149e884576933ef24870cb7507(_D_masked_5, G, __D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, finch_size(_D_masked_5, 0), finch_size(G, 1))
                        _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                    end
                    _init_arg_134 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _init_arg_134, _lo_19, _start_3, D, D_new, G, ) = kernel_54f95e2be0d4418cabbb538a05e165fd(_D_bucket_4, D_new, __D_masked_5_prev_30, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, G, _init_arg_134, finch_size(D_new, 0))
                    _init_arg_134 = glam_release!(_init_arg_134, glam_args)
                    _changed_132 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _changed_132, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_ee03429f7c9f4af3887dbd164eee89cd(__D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, _changed_132)
                    while _changed_132[]
                        _changed_132 = glam_release!(_changed_132, glam_args)
                        __D_bucket_4_prev_133 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                        _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                        _active_31 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_4, 0), ))
                        (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _active_31, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_96ba9d657baf4e37a0bf1e3c38d99a3a(_D_bucket_4, _lo_19, _hi_20, __D_masked_5_prev_30, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _start_3, D, D_new, G, __D_bucket_4_prev_133, _D_masked_5, _active_31, finch_size(_D_bucket_4, 0), finch_size(__D_masked_5_prev_30, 0), finch_size(_active_31, 0))
                        __active_31_stored_64 = glam_stored(_active_31)
                        _push_pull_degree_sum_65 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_67 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_68 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _active_31, _bucket_17, _delta_2, _hi_20, _lo_19, _push_pull_condition_69, _start_3, D, D_new, G, ) = kernel_6c4a64e81d3b4e43a88c430467b2c22c(_active_31, _G_degree_59, _G_T_57, __active_31_stored_64, G, __D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, _push_pull_degree_sum_65, _push_pull_cost_67, _push_pull_cost_68, _push_pull_condition_69, finch_size(_active_31, 0))
                        __active_31_stored_64 = glam_release!(__active_31_stored_64, glam_args)
                        _push_pull_cost_67 = glam_release!(_push_pull_cost_67, glam_args)
                        _push_pull_cost_68 = glam_release!(_push_pull_cost_68, glam_args)
                        _push_pull_degree_sum_65 = glam_release!(_push_pull_degree_sum_65, glam_args)
                        if _push_pull_condition_69[]
                            _push_pull_condition_69 = glam_release!(_push_pull_condition_69, glam_args)
                            _active_result_40 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_57, 0), ))
                            _short_circuit_641 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _active_result_40, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_c067bf24f1784baf9955d018bf396224(_active_31, _G_T_57, __D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, _active_result_40, _short_circuit_641, finch_size(_active_31, 0), finch_size(_G_T_57, 0))
                            _active_31 = glam_release!(_active_31, glam_args)
                            _short_circuit_641 = glam_release!(_short_circuit_641, glam_args)
                        else
                            _push_pull_condition_69 = glam_release!(_push_pull_condition_69, glam_args)
                            _active_result_40 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _active_result_40, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_70907e8386a24bd09709e0ac0245cb2e(_active_31, G, __D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, _active_result_40, finch_size(_active_31, 0), finch_size(G, 1))
                            _active_31 = glam_release!(_active_31, glam_args)
                        end
                        __active_result_40_stored_71 = glam_stored(_active_result_40)
                        _push_pull_degree_sum_72 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_74 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_75 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_76 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_masked_5, _G_T_57, _G_degree_59, _active_result_40, _bucket_17, _delta_2, _hi_20, _lo_19, _push_pull_condition_76, _start_3, D, D_new, G, ) = kernel_e33407a3b3bd488a85f86969d458075a(_D_masked_5, _G_degree_59, __active_result_40_stored_71, _G_T_57, G, __D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _active_result_40, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, _push_pull_degree_sum_72, _push_pull_cost_74, _push_pull_cost_75, _push_pull_condition_76, finch_size(_D_masked_5, 0))
                        __active_result_40_stored_71 = glam_release!(__active_result_40_stored_71, glam_args)
                        _push_pull_cost_74 = glam_release!(_push_pull_cost_74, glam_args)
                        _push_pull_cost_75 = glam_release!(_push_pull_cost_75, glam_args)
                        _push_pull_degree_sum_72 = glam_release!(_push_pull_degree_sum_72, glam_args)
                        if _push_pull_condition_76[]
                            _push_pull_condition_76 = glam_release!(_push_pull_condition_76, glam_args)
                            _D_new_new_38 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_40, 0), ))
                            _short_circuit_791 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_new_new_38, _G_T_57, _G_degree_59, _active_result_40, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_f4c356dac536406b93d9c9ae096392d6(_active_result_40, _D_masked_5, _G_T_57, __D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, _D_new_new_38, _short_circuit_791, finch_size(_active_result_40, 0), finch_size(_D_masked_5, 0))
                            _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                            _short_circuit_791 = glam_release!(_short_circuit_791, glam_args)
                        else
                            _push_pull_condition_76 = glam_release!(_push_pull_condition_76, glam_args)
                            _D_new_new_38 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_40, 0), ))
                            (__D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _D_new_new_38, _G_T_57, _G_degree_59, _active_result_40, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_d5dfc428e4334bffbb8c14b5dd3fd70f(_active_result_40, _D_masked_5, G, __D_bucket_4_prev_133, __D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, _D_new_new_38, finch_size(_active_result_40, 0), finch_size(_D_masked_5, 0))
                            _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                        end
                        _D_new_merged_39 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_40, 0), ))
                        _changed_132 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(D_new, glam_args)
                        (__D_masked_5_prev_30, _D_bucket_4, _G_T_57, _G_degree_59, _bucket_17, _changed_132, _delta_2, _hi_20, _lo_19, _start_3, D, D_new, G, ) = kernel_de8b292658534c21a1eb20e3d0c0ee1c(_active_result_40, _D_new_new_38, D_new, _D_bucket_4, __D_bucket_4_prev_133, __D_masked_5_prev_30, _G_T_57, _G_degree_59, _bucket_17, _delta_2, _hi_20, _lo_19, _start_3, D, G, _D_new_merged_39, _changed_132, finch_size(_active_result_40, 0), finch_size(_D_bucket_4, 0), finch_size(_D_new_merged_39, 0))
                        __D_bucket_4_prev_133 = glam_release!(__D_bucket_4_prev_133, glam_args)
                        _D_new_new_38 = glam_release!(_D_new_new_38, glam_args)
                        _active_result_40 = glam_release!(_active_result_40, glam_args)
                    end
                    _changed_132 = glam_release!(_changed_132, glam_args)
                    break
                end
                _changed_135 = glam_release!(_changed_135, glam_args)
                _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_21 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_T_57, _G_degree_59, _bucket_17, _condition_21, _delta_2, _start_3, D, G, ) = kernel_ce3020bb950e4af5b846f217544d8481(D, _D_bucket_4, _bucket_17, _start_3, _delta_2, _G_T_57, _G_degree_59, G, _remaining_18, _condition_21, finch_size(D, 0), finch_size(_D_bucket_4, 0))
                _D_bucket_4 = glam_release!(_D_bucket_4, glam_args)
                _hi_20 = glam_release!(_hi_20, glam_args)
                _lo_19 = glam_release!(_lo_19, glam_args)
                _remaining_18 = glam_release!(_remaining_18, glam_args)
            end
            _condition_21 = glam_release!(_condition_21, glam_args)
            _G_T_57 = glam_release!(_G_T_57, glam_args)
            _G_degree_59 = glam_release!(_G_degree_59, glam_args)
            _bucket_17 = glam_release!(_bucket_17, glam_args)
            _delta_2 = glam_release!(_delta_2, glam_args)
            _start_3 = glam_release!(_start_3, glam_args)
        else
            _condition_27 = glam_release!(_condition_27, glam_args)
            _G_L_10 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_22 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_23 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_26 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_13, _G_L_10, _bucket_22, _condition_26, _delta_2, _start_3, D, ) = kernel_efc39af83b594d8ca93e1ef4330fd204(_delta_2, G, _start_3, D, _G_L_10, _G_H_13, _bucket_22, _remaining_23, _condition_26, finch_size(G, 0), finch_size(G, 1))
            _remaining_23 = glam_release!(_remaining_23, glam_args)
            while _condition_26[]
                _condition_26 = glam_release!(_condition_26, glam_args)
                _lo_24 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_25 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_143 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _init_arg_143, _lo_24, _start_3, D, ) = kernel_97045ce61af048369a7d1aabb31bddee(_start_3, _bucket_22, _delta_2, D, _G_H_13, _G_L_10, _lo_24, _hi_25, _D_bucket_4, _init_arg_143, finch_size(D, 0))
                _init_arg_143 = glam_release!(_init_arg_143, glam_args)
                _changed_141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _changed_141, _delta_2, _hi_25, _lo_24, _start_3, D, ) = kernel_a2ec636f065d41cda9f6e578f72b750d(_D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, _changed_141)
                while _changed_141[]
                    _changed_141 = glam_release!(_changed_141, glam_args)
                    _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                    (__D_masked_5_prev_32, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_b01c3205889b4cd1b88c9c1cd5489f75(_D_bucket_4, D, _lo_24, _hi_25, _G_L_10, _G_H_13, _bucket_22, _delta_2, _start_3, _D_masked_5, D_new, finch_size(D, 0), finch_size(_G_L_10, 1), finch_size(_D_masked_5, 0), finch_size(D_new, 0))
                    __G_L_10_T_77 = glam_transpose(_G_L_10)
                    __G_L_10_degree_80 = glam_out_degree(_G_L_10)
                    _init_arg_140 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _init_arg_140, _lo_24, _start_3, D, D_new, ) = kernel_a35d82864bbc4bb3bdf9a2d53e7a85a5(_D_bucket_4, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _init_arg_140)
                    _init_arg_140 = glam_release!(_init_arg_140, glam_args)
                    _changed_138 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _changed_138, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_605d00e31017414f983eaa94ad4bfe4e(__D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _changed_138)
                    while _changed_138[]
                        _changed_138 = glam_release!(_changed_138, glam_args)
                        __D_bucket_4_prev_139 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                        _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                        _active_33 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_4, 0), ))
                        (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_33, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_783d9a0f56f146938d3d16f8e44241c3(_D_bucket_4, _lo_24, _hi_25, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _G_H_13, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, __D_bucket_4_prev_139, _D_masked_5, _active_33, finch_size(_D_bucket_4, 0), finch_size(__D_masked_5_prev_32, 0), finch_size(_active_33, 0))
                        __active_33_stored_78 = glam_stored(_active_33)
                        _push_pull_degree_sum_79 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_81 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_82 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_83 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_33, _bucket_22, _delta_2, _hi_25, _lo_24, _push_pull_condition_83, _start_3, D, D_new, ) = kernel_2d494e76a6f4462fa89982b114e3cad8(_active_33, __G_L_10_degree_80, __G_L_10_T_77, __active_33_stored_78, _G_L_10, __D_bucket_4_prev_139, __D_masked_5_prev_32, _D_bucket_4, _D_masked_5, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _push_pull_degree_sum_79, _push_pull_cost_81, _push_pull_cost_82, _push_pull_condition_83, finch_size(_active_33, 0))
                        __active_33_stored_78 = glam_release!(__active_33_stored_78, glam_args)
                        _push_pull_cost_81 = glam_release!(_push_pull_cost_81, glam_args)
                        _push_pull_cost_82 = glam_release!(_push_pull_cost_82, glam_args)
                        _push_pull_degree_sum_79 = glam_release!(_push_pull_degree_sum_79, glam_args)
                        if _push_pull_condition_83[]
                            _push_pull_condition_83 = glam_release!(_push_pull_condition_83, glam_args)
                            _active_result_51 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_L_10_T_77, 0), ))
                            _short_circuit_1250 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_result_51, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_11bac2cd1cdd40a9aa079e96ccd59c14(_active_33, __G_L_10_T_77, __D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _active_result_51, _short_circuit_1250, finch_size(_active_33, 0), finch_size(__G_L_10_T_77, 0))
                            _active_33 = glam_release!(_active_33, glam_args)
                            _short_circuit_1250 = glam_release!(_short_circuit_1250, glam_args)
                        else
                            _push_pull_condition_83 = glam_release!(_push_pull_condition_83, glam_args)
                            _active_result_51 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_10, 1), ))
                            (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_result_51, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_9b36791ff92b4817b2edbef8e39017b5(_active_33, _G_L_10, __D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _active_result_51, finch_size(_active_33, 0), finch_size(_G_L_10, 1))
                            _active_33 = glam_release!(_active_33, glam_args)
                        end
                        __active_result_51_stored_85 = glam_stored(_active_result_51)
                        _push_pull_degree_sum_86 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_88 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_89 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_90 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_result_51, _bucket_22, _delta_2, _hi_25, _lo_24, _push_pull_condition_90, _start_3, D, D_new, ) = kernel_d961445a64134407b4b04ddf8bed47a9(_D_masked_5, __G_L_10_degree_80, __active_result_51_stored_85, __G_L_10_T_77, _G_L_10, __D_bucket_4_prev_139, __D_masked_5_prev_32, _D_bucket_4, _G_H_13, _active_result_51, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _push_pull_degree_sum_86, _push_pull_cost_88, _push_pull_cost_89, _push_pull_condition_90, finch_size(_D_masked_5, 0))
                        __active_result_51_stored_85 = glam_release!(__active_result_51_stored_85, glam_args)
                        _push_pull_cost_88 = glam_release!(_push_pull_cost_88, glam_args)
                        _push_pull_cost_89 = glam_release!(_push_pull_cost_89, glam_args)
                        _push_pull_degree_sum_86 = glam_release!(_push_pull_degree_sum_86, glam_args)
                        if _push_pull_condition_90[]
                            _push_pull_condition_90 = glam_release!(_push_pull_condition_90, glam_args)
                            _D_new_new_49 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_51, 0), ))
                            _short_circuit_1412 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_new_new_49, _G_H_13, _G_L_10, _active_result_51, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_452465404c8b42a6a805a51c65777056(_active_result_51, _D_masked_5, __G_L_10_T_77, __D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_degree_80, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _D_new_new_49, _short_circuit_1412, finch_size(_active_result_51, 0), finch_size(_D_masked_5, 0))
                            _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                            _short_circuit_1412 = glam_release!(_short_circuit_1412, glam_args)
                        else
                            _push_pull_condition_90 = glam_release!(_push_pull_condition_90, glam_args)
                            _D_new_new_49 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_51, 0), ))
                            (__D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _D_new_new_49, _G_H_13, _G_L_10, _active_result_51, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_d6630e6709964e73a2bdfaf8f4b866ba(_active_result_51, _D_masked_5, _G_L_10, __D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _D_new_new_49, finch_size(_active_result_51, 0), finch_size(_D_masked_5, 0))
                            _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                        end
                        _D_new_merged_50 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_51, 0), ))
                        _changed_138 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(D_new, glam_args)
                        (__D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _changed_138, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_3e626469fb0b459db25b9f49fe0bc2e3(_active_result_51, _D_new_new_49, D_new, _D_bucket_4, __D_bucket_4_prev_139, __D_masked_5_prev_32, __G_L_10_T_77, __G_L_10_degree_80, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, _D_new_merged_50, _changed_138, finch_size(_active_result_51, 0), finch_size(_D_bucket_4, 0), finch_size(_D_new_merged_50, 0))
                        __D_bucket_4_prev_139 = glam_release!(__D_bucket_4_prev_139, glam_args)
                        _D_new_new_49 = glam_release!(_D_new_new_49, glam_args)
                        _active_result_51 = glam_release!(_active_result_51, glam_args)
                    end
                    _changed_138 = glam_release!(_changed_138, glam_args)
                    break
                end
                _changed_141 = glam_release!(_changed_141, glam_args)
                _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _remaining_23 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_26 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_5_prev_34, _G_H_13, _G_L_10, _bucket_22, _condition_26, _delta_2, _start_3, D, D_new, ) = kernel_b9416cea460c4e35a9fcf89d1a963bbb(D, _D_bucket_4, _lo_24, _hi_25, _G_H_13, _bucket_22, _start_3, _delta_2, _G_L_10, _D_masked_5, D_new, _remaining_23, _condition_26, finch_size(D, 0), finch_size(_D_bucket_4, 0), finch_size(_G_H_13, 1), finch_size(_D_masked_5, 0), finch_size(D_new, 0))
                _D_bucket_4 = glam_release!(_D_bucket_4, glam_args)
                _hi_25 = glam_release!(_hi_25, glam_args)
                _lo_24 = glam_release!(_lo_24, glam_args)
                _remaining_23 = glam_release!(_remaining_23, glam_args)
                __G_L_10_T_91 = glam_transpose(_G_L_10)
                __G_L_10_degree_93 = glam_out_degree(_G_L_10)
                __G_H_13_T_111 = glam_transpose(_G_H_13)
                __G_H_13_degree_114 = glam_out_degree(_G_H_13)
                while _condition_26[]
                    _condition_26 = glam_release!(_condition_26, glam_args)
                    _lo_24 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_25 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _init_arg_149 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _init_arg_149, _lo_24, _start_3, D, D_new, ) = kernel_3d0d24a877f34a459bb67917364db4d8(_start_3, _bucket_22, _delta_2, D, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, D_new, _lo_24, _hi_25, _D_bucket_4, _init_arg_149, finch_size(D, 0))
                    _init_arg_149 = glam_release!(_init_arg_149, glam_args)
                    _changed_147 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _changed_147, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_1082552e8c764bfca591a746f3d8ca89(__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _changed_147)
                    while _changed_147[]
                        _changed_147 = glam_release!(_changed_147, glam_args)
                        _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_masked_5_prev_32 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _push_pull_degree_sum_92 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_94 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_95 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_96 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _push_pull_condition_96, _start_3, D, ) = kernel_a3f6fb22463246beae8a86ad942a3536(_D_bucket_4, D, _lo_24, _hi_25, __G_L_10_degree_93, __G_L_10_T_91, _G_L_10, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, _G_H_13, _bucket_22, _delta_2, _start_3, _D_masked_5, __D_masked_5_prev_32, _push_pull_degree_sum_92, _push_pull_cost_94, _push_pull_cost_95, _push_pull_condition_96, finch_size(D, 0), finch_size(_D_masked_5, 0))
                        _push_pull_cost_94 = glam_release!(_push_pull_cost_94, glam_args)
                        _push_pull_cost_95 = glam_release!(_push_pull_cost_95, glam_args)
                        _push_pull_degree_sum_92 = glam_release!(_push_pull_degree_sum_92, glam_args)
                        D_new = glam_release!(D_new, glam_args)
                        if _push_pull_condition_96[]
                            _push_pull_condition_96 = glam_release!(_push_pull_condition_96, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__G_L_10_T_91, 0), ))
                            _short_circuit_1776 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_e113677055c942c997173f4b8a72e2d1(_D_masked_5, __G_L_10_T_91, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _short_circuit_1776, finch_size(_D_masked_5, 0), finch_size(__G_L_10_T_91, 0))
                            _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                            _short_circuit_1776 = glam_release!(_short_circuit_1776, glam_args)
                        else
                            _push_pull_condition_96 = glam_release!(_push_pull_condition_96, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_10, 1), ))
                            (__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_ae7b7c6c62904ef3a34191ba04718509(_D_masked_5, _G_L_10, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, finch_size(_D_masked_5, 0), finch_size(_G_L_10, 1))
                            _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                        end
                        _init_arg_146 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _init_arg_146, _lo_24, _start_3, D, D_new, ) = kernel_532821e0a92e42cc936335ac4580c979(_D_bucket_4, D_new, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, _init_arg_146, finch_size(D_new, 0))
                        _init_arg_146 = glam_release!(_init_arg_146, glam_args)
                        _changed_144 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _changed_144, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_a89783a4d9d4483e9844ee9362b8b721(__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _changed_144)
                        while _changed_144[]
                            _changed_144 = glam_release!(_changed_144, glam_args)
                            __D_bucket_4_prev_145 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                            _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_4, 0), ))
                            _active_33 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_4, 0), ))
                            (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_33, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_c966c4f8052346d38dc494b559811612(_D_bucket_4, _lo_24, _hi_25, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, __D_bucket_4_prev_145, _D_masked_5, _active_33, finch_size(_D_bucket_4, 0), finch_size(__D_masked_5_prev_32, 0), finch_size(_active_33, 0))
                            __active_33_stored_98 = glam_stored(_active_33)
                            _push_pull_degree_sum_99 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_101 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _push_pull_cost_102 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_33, _bucket_22, _delta_2, _hi_25, _lo_24, _push_pull_condition_103, _start_3, D, D_new, ) = kernel_b8bd3aa5bb6648f6b871c6f611a79358(_active_33, __G_L_10_degree_93, __G_L_10_T_91, __active_33_stored_98, _G_L_10, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, _D_bucket_4, _D_masked_5, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _push_pull_degree_sum_99, _push_pull_cost_101, _push_pull_cost_102, _push_pull_condition_103, finch_size(_active_33, 0))
                            __active_33_stored_98 = glam_release!(__active_33_stored_98, glam_args)
                            _push_pull_cost_101 = glam_release!(_push_pull_cost_101, glam_args)
                            _push_pull_cost_102 = glam_release!(_push_pull_cost_102, glam_args)
                            _push_pull_degree_sum_99 = glam_release!(_push_pull_degree_sum_99, glam_args)
                            if _push_pull_condition_103[]
                                _push_pull_condition_103 = glam_release!(_push_pull_condition_103, glam_args)
                                _active_result_44 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_L_10_T_91, 0), ))
                                _short_circuit_2109 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_result_44, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_c19e77c4b0c1411dbfcec5c107f6dced(_active_33, __G_L_10_T_91, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _active_result_44, _short_circuit_2109, finch_size(_active_33, 0), finch_size(__G_L_10_T_91, 0))
                                _active_33 = glam_release!(_active_33, glam_args)
                                _short_circuit_2109 = glam_release!(_short_circuit_2109, glam_args)
                            else
                                _push_pull_condition_103 = glam_release!(_push_pull_condition_103, glam_args)
                                _active_result_44 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_10, 1), ))
                                (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_result_44, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_b847f1fada80448b921f1686794fd909(_active_33, _G_L_10, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _active_result_44, finch_size(_active_33, 0), finch_size(_G_L_10, 1))
                                _active_33 = glam_release!(_active_33, glam_args)
                            end
                            __active_result_44_stored_105 = glam_stored(_active_result_44)
                            _push_pull_degree_sum_106 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_108 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _push_pull_cost_109 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_masked_5, _G_H_13, _G_L_10, _active_result_44, _bucket_22, _delta_2, _hi_25, _lo_24, _push_pull_condition_110, _start_3, D, D_new, ) = kernel_58ae787e7c90406ba467ad4ae5c1d06a(_D_masked_5, __G_L_10_degree_93, __active_result_44_stored_105, __G_L_10_T_91, _G_L_10, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, _D_bucket_4, _G_H_13, _active_result_44, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _push_pull_degree_sum_106, _push_pull_cost_108, _push_pull_cost_109, _push_pull_condition_110, finch_size(_D_masked_5, 0))
                            __active_result_44_stored_105 = glam_release!(__active_result_44_stored_105, glam_args)
                            _push_pull_cost_108 = glam_release!(_push_pull_cost_108, glam_args)
                            _push_pull_cost_109 = glam_release!(_push_pull_cost_109, glam_args)
                            _push_pull_degree_sum_106 = glam_release!(_push_pull_degree_sum_106, glam_args)
                            if _push_pull_condition_110[]
                                _push_pull_condition_110 = glam_release!(_push_pull_condition_110, glam_args)
                                _D_new_new_42 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                                _short_circuit_2301 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_new_new_42, _G_H_13, _G_L_10, _active_result_44, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_259ec4b0ef784f79a0ff9429c81d2467(_active_result_44, _D_masked_5, __G_L_10_T_91, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _D_new_new_42, _short_circuit_2301, finch_size(_active_result_44, 0), finch_size(_D_masked_5, 0))
                                _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                                _short_circuit_2301 = glam_release!(_short_circuit_2301, glam_args)
                            else
                                _push_pull_condition_110 = glam_release!(_push_pull_condition_110, glam_args)
                                _D_new_new_42 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                                (__D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _D_new_new_42, _G_H_13, _G_L_10, _active_result_44, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_b543a234df9d4460aa1407eb2bbc6126(_active_result_44, _D_masked_5, _G_L_10, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, _D_new_new_42, finch_size(_active_result_44, 0), finch_size(_D_masked_5, 0))
                                _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                            end
                            _D_new_merged_43 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                            _changed_144 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(D_new, glam_args)
                            (__D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_bucket_4, _G_H_13, _G_L_10, _bucket_22, _changed_144, _delta_2, _hi_25, _lo_24, _start_3, D, D_new, ) = kernel_70b008ea64b44114a9b1289ebda3b42c(_active_result_44, _D_new_new_42, D_new, _D_bucket_4, __D_bucket_4_prev_145, __D_masked_5_prev_32, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _bucket_22, _delta_2, _hi_25, _lo_24, _start_3, D, _D_new_merged_43, _changed_144, finch_size(_active_result_44, 0), finch_size(_D_bucket_4, 0), finch_size(_D_new_merged_43, 0))
                            __D_bucket_4_prev_145 = glam_release!(__D_bucket_4_prev_145, glam_args)
                            _D_new_new_42 = glam_release!(_D_new_new_42, glam_args)
                            _active_result_44 = glam_release!(_active_result_44, glam_args)
                        end
                        _changed_144 = glam_release!(_changed_144, glam_args)
                        break
                    end
                    _changed_147 = glam_release!(_changed_147, glam_args)
                    _D_masked_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_35 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_H_13, _G_L_10, _active_35, _bucket_22, _delta_2, _start_3, D, D_new, ) = kernel_9d29b55485b441ebaf3752690103ebe8(D, _D_bucket_4, _lo_24, _hi_25, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _bucket_22, _delta_2, _start_3, D_new, _D_masked_5, _active_35, finch_size(D, 0), finch_size(_D_bucket_4, 0), finch_size(__D_masked_5_prev_34, 0), finch_size(_active_35, 0))
                    _D_bucket_4 = glam_release!(_D_bucket_4, glam_args)
                    _hi_25 = glam_release!(_hi_25, glam_args)
                    _lo_24 = glam_release!(_lo_24, glam_args)
                    __active_35_stored_112 = glam_stored(_active_35)
                    _push_pull_degree_sum_113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_115 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_116 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_117 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_H_13, _G_L_10, _active_35, _bucket_22, _delta_2, _push_pull_condition_117, _start_3, D, D_new, ) = kernel_2147446a4230426cade5e72d839a6863(_active_35, __G_H_13_degree_114, __G_H_13_T_111, __active_35_stored_112, _G_H_13, __D_masked_5_prev_34, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, _push_pull_degree_sum_113, _push_pull_cost_115, _push_pull_cost_116, _push_pull_condition_117, finch_size(_active_35, 0))
                    __active_35_stored_112 = glam_release!(__active_35_stored_112, glam_args)
                    _push_pull_cost_115 = glam_release!(_push_pull_cost_115, glam_args)
                    _push_pull_cost_116 = glam_release!(_push_pull_cost_116, glam_args)
                    _push_pull_degree_sum_113 = glam_release!(_push_pull_degree_sum_113, glam_args)
                    if _push_pull_condition_117[]
                        _push_pull_condition_117 = glam_release!(_push_pull_condition_117, glam_args)
                        _active_result_48 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_H_13_T_111, 0), ))
                        _short_circuit_2544 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_H_13, _G_L_10, _active_result_48, _bucket_22, _delta_2, _start_3, D, D_new, ) = kernel_a4150dc0c0c941fa8f59705104a1d292(_active_35, __G_H_13_T_111, __D_masked_5_prev_34, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_H_13, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, _active_result_48, _short_circuit_2544, finch_size(_active_35, 0), finch_size(__G_H_13_T_111, 0))
                        _active_35 = glam_release!(_active_35, glam_args)
                        _short_circuit_2544 = glam_release!(_short_circuit_2544, glam_args)
                    else
                        _push_pull_condition_117 = glam_release!(_push_pull_condition_117, glam_args)
                        _active_result_48 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13, 1), ))
                        (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_H_13, _G_L_10, _active_result_48, _bucket_22, _delta_2, _start_3, D, D_new, ) = kernel_3d2013eee4ad4118be86f9576916431b(_active_35, _G_H_13, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, _active_result_48, finch_size(_active_35, 0), finch_size(_G_H_13, 1))
                        _active_35 = glam_release!(_active_35, glam_args)
                    end
                    __active_result_48_stored_119 = glam_stored(_active_result_48)
                    _push_pull_degree_sum_120 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_122 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_123 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_124 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_masked_5, _G_H_13, _G_L_10, _active_result_48, _bucket_22, _delta_2, _push_pull_condition_124, _start_3, D, D_new, ) = kernel_ef7c5679795d4faa8b31934fc000fb02(_D_masked_5, __G_H_13_degree_114, __active_result_48_stored_119, __G_H_13_T_111, _G_H_13, __D_masked_5_prev_34, __G_L_10_T_91, __G_L_10_degree_93, _G_L_10, _active_result_48, _bucket_22, _delta_2, _start_3, D, D_new, _push_pull_degree_sum_120, _push_pull_cost_122, _push_pull_cost_123, _push_pull_condition_124, finch_size(_D_masked_5, 0))
                    __active_result_48_stored_119 = glam_release!(__active_result_48_stored_119, glam_args)
                    _push_pull_cost_122 = glam_release!(_push_pull_cost_122, glam_args)
                    _push_pull_cost_123 = glam_release!(_push_pull_cost_123, glam_args)
                    _push_pull_degree_sum_120 = glam_release!(_push_pull_degree_sum_120, glam_args)
                    if _push_pull_condition_124[]
                        _push_pull_condition_124 = glam_release!(_push_pull_condition_124, glam_args)
                        _D_new_new_46 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                        _short_circuit_2697 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_new_new_46, _G_H_13, _G_L_10, _active_result_48, _bucket_22, _delta_2, _start_3, D, D_new, ) = kernel_4ea5bed2084e4eb0ac441715316e3783(_active_result_48, _D_masked_5, __G_H_13_T_111, __D_masked_5_prev_34, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, _D_new_new_46, _short_circuit_2697, finch_size(_active_result_48, 0), finch_size(_D_masked_5, 0))
                        _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                        _short_circuit_2697 = glam_release!(_short_circuit_2697, glam_args)
                    else
                        _push_pull_condition_124 = glam_release!(_push_pull_condition_124, glam_args)
                        _D_new_new_46 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                        (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _D_new_new_46, _G_H_13, _G_L_10, _active_result_48, _bucket_22, _delta_2, _start_3, D, D_new, ) = kernel_1c12dcb15c1246a3a094d6788651197f(_active_result_48, _D_masked_5, _G_H_13, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_L_10, _bucket_22, _delta_2, _start_3, D, D_new, _D_new_new_46, finch_size(_active_result_48, 0), finch_size(_D_masked_5, 0))
                        _D_masked_5 = glam_release!(_D_masked_5, glam_args)
                    end
                    _D_new_merged_47 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                    _remaining_23 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_26 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(D_new, glam_args)
                    (__D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _bucket_22, _condition_26, _delta_2, _start_3, D, D_new, ) = kernel_d41700be30c349a2a9ab2ed611a38bec(_active_result_48, _D_new_new_46, D_new, D, _bucket_22, _start_3, _delta_2, __D_masked_5_prev_34, __G_H_13_T_111, __G_H_13_degree_114, __G_L_10_T_91, __G_L_10_degree_93, _G_H_13, _G_L_10, _D_new_merged_47, _remaining_23, _condition_26, finch_size(_active_result_48, 0), finch_size(D, 0), finch_size(_D_new_merged_47, 0))
                    _D_new_new_46 = glam_release!(_D_new_new_46, glam_args)
                    _active_result_48 = glam_release!(_active_result_48, glam_args)
                    _remaining_23 = glam_release!(_remaining_23, glam_args)
                end
                _condition_26 = glam_release!(_condition_26, glam_args)
                break
            end
            _condition_26 = glam_release!(_condition_26, glam_args)
            _G_H_13 = glam_release!(_G_H_13, glam_args)
            _G_L_10 = glam_release!(_G_L_10, glam_args)
            _bucket_22 = glam_release!(_bucket_22, glam_args)
            _delta_2 = glam_release!(_delta_2, glam_args)
            _start_3 = glam_release!(_start_3, glam_args)
        end
    else
        _condition_29 = glam_release!(_condition_29, glam_args)
        _init_arg_155 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_155, D, G, ) = kernel_5caa5b50cd4e46138b53067dbf174abd(D, G, _init_arg_155)
        _init_arg_155 = glam_release!(_init_arg_155, glam_args)
        _changed_153 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_153, D, G, ) = kernel_0eed68953cd1498eac3642a458252847(D, G, _changed_153)
        while _changed_153[]
            _changed_153 = glam_release!(_changed_153, glam_args)
            _D_prev_36 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            (_D_prev_36, D, D_new, G, ) = kernel_fa2dded4a5b34f6e9ef8515a96373162(D, G, _D_prev_36, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _G_T_125 = glam_transpose(G)
            _G_degree_128 = glam_out_degree(G)
            _init_arg_152 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_36, _G_T_125, _G_degree_128, _init_arg_152, D, D_new, G, ) = kernel_b9850cc953b94efcbb82cbe6f16303b3(D, _D_prev_36, _G_T_125, _G_degree_128, D_new, G, _init_arg_152)
            _init_arg_152 = glam_release!(_init_arg_152, glam_args)
            _changed_150 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_36, _G_T_125, _G_degree_128, _changed_150, D, D_new, G, ) = kernel_061d06fb631d4f2893bee0219b0d9fa2(_D_prev_36, _G_T_125, _G_degree_128, D, D_new, G, _changed_150)
            while _changed_150[]
                _changed_150 = glam_release!(_changed_150, glam_args)
                _D_prev_151 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _active_37 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                (_D_prev_151, _D_prev_36, _G_T_125, _G_degree_128, _active_37, D, D_new, G, ) = kernel_71a0aaabf4354d0a920c26102458861d(D, _D_prev_36, _G_T_125, _G_degree_128, D_new, G, _D_prev_151, _active_37, finch_size(D, 0), finch_size(_D_prev_36, 0), finch_size(_active_37, 0))
                __active_37_stored_126 = glam_stored(_active_37)
                _push_pull_degree_sum_127 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_129 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_130 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_151, _D_prev_36, _G_T_125, _G_degree_128, _active_37, _push_pull_condition_131, D, D_new, G, ) = kernel_934eddb321c948508e91fb3ac8f3e960(_active_37, D, _G_degree_128, _G_T_125, __active_37_stored_126, G, _D_prev_151, _D_prev_36, D_new, _push_pull_degree_sum_127, _push_pull_cost_129, _push_pull_cost_130, _push_pull_condition_131, finch_size(_active_37, 0))
                __active_37_stored_126 = glam_release!(__active_37_stored_126, glam_args)
                _push_pull_cost_129 = glam_release!(_push_pull_cost_129, glam_args)
                _push_pull_cost_130 = glam_release!(_push_pull_cost_130, glam_args)
                _push_pull_degree_sum_127 = glam_release!(_push_pull_degree_sum_127, glam_args)
                if _push_pull_condition_131[]
                    _push_pull_condition_131 = glam_release!(_push_pull_condition_131, glam_args)
                    _D_new_new_54 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_125, 0), ))
                    _short_circuit_2985 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_new_new_54, _D_prev_151, _D_prev_36, _G_T_125, _G_degree_128, D, D_new, G, ) = kernel_075bbfa7474446559c5e29523c6d5021(_active_37, D, _G_T_125, _D_prev_151, _D_prev_36, _G_degree_128, D_new, G, _D_new_new_54, _short_circuit_2985, finch_size(_active_37, 0), finch_size(_G_T_125, 0))
                    _active_37 = glam_release!(_active_37, glam_args)
                    _short_circuit_2985 = glam_release!(_short_circuit_2985, glam_args)
                else
                    _push_pull_condition_131 = glam_release!(_push_pull_condition_131, glam_args)
                    _D_new_new_54 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (_D_new_new_54, _D_prev_151, _D_prev_36, _G_T_125, _G_degree_128, D, D_new, G, ) = kernel_da7e81d03bc8410186a09fa70b0cf9cd(_active_37, D, G, _D_prev_151, _D_prev_36, _G_T_125, _G_degree_128, D_new, _D_new_new_54, finch_size(_active_37, 0), finch_size(G, 1))
                    _active_37 = glam_release!(_active_37, glam_args)
                end
                _D_new_merged_55 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), ))
                _changed_150 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_36, _G_T_125, _G_degree_128, _changed_150, D, D_new, G, ) = kernel_0f890538ae0b42fd9228a446f7ca4ce3(D_new, _D_new_new_54, D, _D_prev_151, _D_prev_36, _G_T_125, _G_degree_128, G, _D_new_merged_55, _changed_150, finch_size(D_new, 0), finch_size(D, 0), finch_size(_D_new_merged_55, 0))
                _D_new_new_54 = glam_release!(_D_new_new_54, glam_args)
                _D_prev_151 = glam_release!(_D_prev_151, glam_args)
            end
            _changed_150 = glam_release!(_changed_150, glam_args)
            break
        end
        _changed_153 = glam_release!(_changed_153, glam_args)
    end
    return (D, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = sssp(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
