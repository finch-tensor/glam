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
    Finch.@finch_kernel function kernel_bf1feacf77a047bf8826631c6fbf4b6b(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#21 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_a97de3882a9b451ab60d58511d152076(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#5 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13, #G_L#10, #bucket#4, #condition#20, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_5ccd29645ccb4007b7ddddfb73433c8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v2 .= 0.0
        for v18 = 1:v11
            for v19 = 1:v12
                v2[] += ifelse(!isequal(v0[v19,v18],Inf),abs(v0[v19,v18]),0.0)
            end
        end
        v3 .= 0
        for v20 = 1:v11
            for v21 = 1:v12
                v3[] += !isequal(v0[v21,v20],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v22 = 1:v11
            for v23 = 1:v12
                if !isequal(ifelse(!((v4[] <= v0[v23,v22])),v0[v23,v22],Inf),Inf)
                    v5[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(!((v4[] <= v0[v23,v22])),v0[v23,v22],Inf)
                end
            end
        end
        v6 .= Inf
        for v24 = 1:v11
            for v25 = 1:v12
                if !isequal(ifelse((v4[] <= v0[v25,v24]),v0[v25,v24],Inf),Inf)
                    v6[v25,v24] <<Finch.initwrite(Inf)>>= ifelse((v4[] <= v0[v25,v24]),v0[v25,v24],Inf)
                end
            end
        end
        v7 .= Inf
        for v26 = 1:v13
            v7[] <<min>>= v1[v26]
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

# block kernel 3
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#104 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #init_arg#104, #lo#8, #start#3, D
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
    Finch.@finch_kernel function kernel_f94c598e9695489fa1a6a36496cf65a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 4
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #changed#102, #delta#2, #hi#9, #lo#8, #start#3, D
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
    Finch.@finch_kernel function kernel_c7a17da823874586ad59c869ac26b426(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 5
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#7_prev#23, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_3fa8e4ec4fa34fd4a03408aa8bfe228e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v14,v17,v18)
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

# block kernel 6
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#101 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #init_arg#101, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_88daca98eb0d47918669335e7f915944(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v13,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#99 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #changed#99, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_289aed8a36074663967c32fe33b71b76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 8
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active#24, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_d0bf29ac3fca48dc9d5f8460b5f43a6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v29)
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

# block kernel 9
# arguments: #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#24_stored#45 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#46 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#48 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#49 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#50 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active#24, #bucket#4, #delta#2, #hi#9, #lo#8, #push_pull_condition#50, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_4487532954be48639bec0a643f84c3fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

# block kernel 10
# arguments: #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#499 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active_result#38, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_77afb14abb094b638964cfce6ba845a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 11
# arguments: #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active_result#38, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_6f97170944d54f82b5a34dd790cf7773(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

# block kernel 12
# arguments: #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#38_stored#52 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#53 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#55 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#56 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#57 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active_result#38, #bucket#4, #delta#2, #hi#9, #lo#8, #push_pull_condition#57, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_f3f44a303f3545e3830050437033cb06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

# block kernel 13
# arguments: #active_result#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#661 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_new_new#36, #G_H#13, #G_L#10, #active_result#38, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_abc2a7b35dc14c23a8cfa76f32efbbe4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 14
# arguments: #active_result#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#6_prev#100, ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #D_new_new#36, #G_H#13, #G_L#10, #active_result#38, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_4d1bc8fb2a7b457fb2c9f026d96ab0dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 15
# arguments: #active_result#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#36 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#6_prev#100 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#44 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#47 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_merged#37 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#99 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#23, ##G_L#10_T#44, ##G_L#10_degree#47, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #changed#99, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_c56d6f589c404dc8ba20129391d45313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21,v32)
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

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#5 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#25, #G_H#13, #G_L#10, #bucket#4, #condition#20, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_e39fae5813a7491687a437187e274c42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v19,v20)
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

# block kernel 17
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#110 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #init_arg#110, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_42638fd71b80444487fe84c076cfbc7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 18
# arguments: ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #changed#108, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_13735ff7057a48119cbbce83b305096a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 19
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#61 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#62 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#63 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #lo#8, #push_pull_condition#63, #start#3, D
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
    Finch.@finch_kernel function kernel_32354a32c6fc40bdbffa7df9cc9aa448(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v33)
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

# block kernel 20
# arguments: #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1025 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_44989746ce4940398c89ae15570efc62(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 21
# arguments: #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_4bccf4677d7e4df280bdc6c7ae3701d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

# block kernel 22
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#107 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #delta#2, #hi#9, #init_arg#107, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_b50074edb45f49d0a173999a687b5f50(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v32 = 1:v18
            v0[v32] <<min>>= v1[v32]
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v16,v13,v14,v15,v1
    end
end)

# block kernel 23
# arguments: ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#105 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #changed#105, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_fa741b2b038247e1bbb6c8dfe926c1fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 24
# arguments: #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active#24, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_ae3033238ed14bd5b969f7f1611a0531(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v36)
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

# block kernel 25
# arguments: #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#24_stored#65 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#68 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#69 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#70 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active#24, #bucket#4, #delta#2, #hi#9, #lo#8, #push_pull_condition#70, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_5437a5b17c99425098cc532dcd5a614a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

# block kernel 26
# arguments: #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1358 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active_result#31, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_fda0636480114fd7a4ec2d146260790c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

# block kernel 27
# arguments: #active#24 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active_result#31, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_b198c7d901e24d479ece39faa2dc262f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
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

# block kernel 28
# arguments: #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#31_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#75 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#77 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_masked#7, #G_H#13, #G_L#10, #active_result#31, #bucket#4, #delta#2, #hi#9, #lo#8, #push_pull_condition#77, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_801e8abc8dfd47eaa023f3748a1e926b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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

# block kernel 29
# arguments: #active_result#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1550 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_new_new#29, #G_H#13, #G_L#10, #active_result#31, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_655a96acb04c4708a84eec9564d9ed9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

# block kernel 30
# arguments: #active_result#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#6_prev#106, ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #D_new_new#29, #G_H#13, #G_L#10, #active_result#31, #bucket#4, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_8e87c45276634dcc9a70ed79d37c8798(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

# block kernel 31
# arguments: #active_result#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#6_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#23 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_merged#30 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#105 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#23, ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_bucket#6, #G_H#13, #G_L#10, #bucket#4, #changed#105, #delta#2, #hi#9, #lo#8, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_965f667fec7843de98af97b9e342c2d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v24,v39)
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

# block kernel 32
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#8 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_masked#7, #G_H#13, #G_L#10, #active#26, #bucket#4, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_b8fffe9e9afe48929f00dd85da2bfcf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v32)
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

# block kernel 33
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26_stored#79 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#80 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#82 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#83 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_masked#7, #G_H#13, #G_L#10, #active#26, #bucket#4, #delta#2, #push_pull_condition#84, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_b8b5ca6bfb0747bcb8f59cc377a8ce3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 34
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1793 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_masked#7, #G_H#13, #G_L#10, #active_result#35, #bucket#4, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_0e8d0ee397ce4d08901a92752dbb39da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 35
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_masked#7, #G_H#13, #G_L#10, #active_result#35, #bucket#4, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_88a33fc20f62413aa9f2a59ab1e02897(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 36
# arguments: #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#35_stored#86 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#89 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#91 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_masked#7, #G_H#13, #G_L#10, #active_result#35, #bucket#4, #delta#2, #push_pull_condition#91, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_215b8b4522994642b1299ec1f90ed70a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 37
# arguments: #active_result#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#33 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1946 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_new_new#33, #G_H#13, #G_L#10, #active_result#35, #bucket#4, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_dcc5381657d9410ca6d155d5cc15c8a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 38
# arguments: #active_result#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_masked#7 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#33 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #D_new_new#33, #G_H#13, #G_L#10, #active_result#35, #bucket#4, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_67e9d4b46d694c649f37abc846d30709(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 39
# arguments: #active_result#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#33 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_masked#7_prev#25 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#78 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#81 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#58 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#60 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#34 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#5 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_masked#7_prev#25, ##G_H#13_T#78, ##G_H#13_degree#81, ##G_L#10_T#58, ##G_L#10_degree#60, #G_H#13, #G_L#10, #bucket#4, #condition#20, #delta#2, #start#3, D, D_new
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
    Finch.@finch_kernel function kernel_bcd9233737b04913b23e98ced2275984(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v32)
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

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#116 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#116, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_cce4b34afbd14235ad24d49e758149c1(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#114 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#114, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2a718e0ce6b6467ea28a7d3ea4d164d6(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 42
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#27, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_93f17a03073b48a989b9f045e74e3338(v0,v1,v2,v3,v4,v6,v8)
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

# block kernel 43
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#113 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#27, #G_T#92, #G_degree#95, #init_arg#113, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0e59bdb01d96466fbc7e8658111ce1ab(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v0,v4,v5
    end
end)

# block kernel 44
# arguments: #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#111 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#27, #G_T#92, #G_degree#95, #changed#111, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6ef741e965a648b98c7ee925375f2239(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 45
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#112 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#112, #D_prev#27, #G_T#92, #G_degree#95, #active#28, D, D_new, G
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
    Finch.@finch_kernel function kernel_c578cbe593ba4cd892938aca910548b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v17)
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

# block kernel 46
# arguments: #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#112 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#96 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#98 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#112, #D_prev#27, #G_T#92, #G_degree#95, #active#28, #push_pull_condition#98, D, D_new, G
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
    Finch.@finch_kernel function kernel_3dd32212dc6e42ad966ea10811a3ee54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 47
# arguments: #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#112 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#41 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2234 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_new_new#41, #D_prev#112, #D_prev#27, #G_T#92, #G_degree#95, D, D_new, G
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
    Finch.@finch_kernel function kernel_e16f7fd3c5e94118b8283856ff58529a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 48
# arguments: #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#112 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#41 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_new_new#41, #D_prev#112, #D_prev#27, #G_T#92, #G_degree#95, D, D_new, G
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
    Finch.@finch_kernel function kernel_40bbbde83d55475986a41c4ff2376aaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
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

# block kernel 49
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#41 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#112 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#27 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#92 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#95 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#42 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#111 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#27, #G_T#92, #G_degree#95, #changed#111, D, D_new, G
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
    Finch.@finch_kernel function kernel_ba078aa8ca6647529027d79568f38dad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v20)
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
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function sssp(G, source)
    local _init_arg_0, D, _ok_21, _condition_22, _total_16, _count_17, _delta_2, _G_L_10, _G_H_13, _start_3, _bucket_4, _remaining_5, _condition_20, _lo_8, _hi_9, _D_bucket_6, _init_arg_104, _changed_102, _D_masked_7, D_new, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _init_arg_101, _changed_99, __D_bucket_6_prev_100, _active_24, __active_24_stored_45, _push_pull_degree_sum_46, _push_pull_cost_48, _push_pull_cost_49, _push_pull_condition_50, _active_result_38, _short_circuit_499, __active_result_38_stored_52, _push_pull_degree_sum_53, _push_pull_cost_55, _push_pull_cost_56, _push_pull_condition_57, _D_new_new_36, _short_circuit_661, _D_new_merged_37, __D_masked_7_prev_25, __G_L_10_T_58, __G_L_10_degree_60, __G_H_13_T_78, __G_H_13_degree_81, _init_arg_110, _changed_108, _push_pull_degree_sum_59, _push_pull_cost_61, _push_pull_cost_62, _push_pull_condition_63, _short_circuit_1025, _init_arg_107, _changed_105, __D_bucket_6_prev_106, __active_24_stored_65, _push_pull_degree_sum_66, _push_pull_cost_68, _push_pull_cost_69, _push_pull_condition_70, _active_result_31, _short_circuit_1358, __active_result_31_stored_72, _push_pull_degree_sum_73, _push_pull_cost_75, _push_pull_cost_76, _push_pull_condition_77, _D_new_new_29, _short_circuit_1550, _D_new_merged_30, _active_26, __active_26_stored_79, _push_pull_degree_sum_80, _push_pull_cost_82, _push_pull_cost_83, _push_pull_condition_84, _active_result_35, _short_circuit_1793, __active_result_35_stored_86, _push_pull_degree_sum_87, _push_pull_cost_89, _push_pull_cost_90, _push_pull_condition_91, _D_new_new_33, _short_circuit_1946, _D_new_merged_34, _init_arg_116, _changed_114, _D_prev_27, _G_T_92, _G_degree_95, _init_arg_113, _changed_111, _D_prev_112, _active_28, __active_28_stored_93, _push_pull_degree_sum_94, _push_pull_cost_96, _push_pull_cost_97, _push_pull_condition_98, _D_new_new_41, _short_circuit_2234, _D_new_merged_42
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_bf1feacf77a047bf8826631c6fbf4b6b(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _ok_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_22, D, G, ) = kernel_a97de3882a9b451ab60d58511d152076(D, source, G, _ok_21, _condition_22, finch_size(G, 0), finch_size(G, 1))
    _ok_21 = glam_release!(_ok_21, glam_args)
    if _condition_22[]
        _condition_22 = glam_release!(_condition_22, glam_args)
        _total_16 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_L_10 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _G_H_13 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _start_3 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _bucket_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _remaining_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_20 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_G_H_13, _G_L_10, _bucket_4, _condition_20, _delta_2, _start_3, D, ) = kernel_5ccd29645ccb4007b7ddddfb73433c8a(G, D, _total_16, _count_17, _delta_2, _G_L_10, _G_H_13, _start_3, _bucket_4, _remaining_5, _condition_20, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_17 = glam_release!(_count_17, glam_args)
        _remaining_5 = glam_release!(_remaining_5, glam_args)
        _total_16 = glam_release!(_total_16, glam_args)
        while _condition_20[]
            _condition_20 = glam_release!(_condition_20, glam_args)
            _lo_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _hi_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _D_bucket_6 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _init_arg_104 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _init_arg_104, _lo_8, _start_3, D, ) = kernel_f94c598e9695489fa1a6a36496cf65a3(_start_3, _bucket_4, _delta_2, D, _G_H_13, _G_L_10, _lo_8, _hi_9, _D_bucket_6, _init_arg_104, finch_size(D, 0))
            _init_arg_104 = glam_release!(_init_arg_104, glam_args)
            _changed_102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _changed_102, _delta_2, _hi_9, _lo_8, _start_3, D, ) = kernel_c7a17da823874586ad59c869ac26b426(_D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, _changed_102)
            while _changed_102[]
                _changed_102 = glam_release!(_changed_102, glam_args)
                _D_masked_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_6, 0), ))
                (__D_masked_7_prev_23, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_3fa8e4ec4fa34fd4a03408aa8bfe228e(_D_bucket_6, D, _lo_8, _hi_9, _G_L_10, _G_H_13, _bucket_4, _delta_2, _start_3, _D_masked_7, D_new, finch_size(D, 0), finch_size(_G_L_10, 1), finch_size(_D_masked_7, 0), finch_size(D_new, 0))
                __G_L_10_T_44 = glam_transpose(_G_L_10)
                __G_L_10_degree_47 = glam_out_degree(_G_L_10)
                _init_arg_101 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _init_arg_101, _lo_8, _start_3, D, D_new, ) = kernel_88daca98eb0d47918669335e7f915944(_D_bucket_6, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _init_arg_101)
                _init_arg_101 = glam_release!(_init_arg_101, glam_args)
                _changed_99 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _changed_99, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_289aed8a36074663967c32fe33b71b76(__D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _changed_99)
                while _changed_99[]
                    _changed_99 = glam_release!(_changed_99, glam_args)
                    __D_bucket_6_prev_100 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_6, 0), ))
                    _D_masked_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_6, 0), ))
                    _active_24 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_bucket_6, 0), ))
                    (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_24, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_d0bf29ac3fca48dc9d5f8460b5f43a6c(_D_bucket_6, _lo_8, _hi_9, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _G_H_13, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, __D_bucket_6_prev_100, _D_masked_7, _active_24, finch_size(_D_bucket_6, 0), finch_size(__D_masked_7_prev_23, 0), finch_size(_active_24, 0))
                    __active_24_stored_45 = glam_stored(_active_24)
                    _push_pull_degree_sum_46 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_48 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_49 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_50 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_24, _bucket_4, _delta_2, _hi_9, _lo_8, _push_pull_condition_50, _start_3, D, D_new, ) = kernel_4487532954be48639bec0a643f84c3fb(_active_24, __G_L_10_degree_47, __G_L_10_T_44, __active_24_stored_45, _G_L_10, __D_bucket_6_prev_100, __D_masked_7_prev_23, _D_bucket_6, _D_masked_7, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _push_pull_degree_sum_46, _push_pull_cost_48, _push_pull_cost_49, _push_pull_condition_50, finch_size(_active_24, 0))
                    __active_24_stored_45 = glam_release!(__active_24_stored_45, glam_args)
                    _push_pull_cost_48 = glam_release!(_push_pull_cost_48, glam_args)
                    _push_pull_cost_49 = glam_release!(_push_pull_cost_49, glam_args)
                    _push_pull_degree_sum_46 = glam_release!(_push_pull_degree_sum_46, glam_args)
                    if _push_pull_condition_50[]
                        _push_pull_condition_50 = glam_release!(_push_pull_condition_50, glam_args)
                        _active_result_38 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_L_10_T_44, 0), ))
                        _short_circuit_499 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_result_38, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_77afb14abb094b638964cfce6ba845a5(_active_24, __G_L_10_T_44, __D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _active_result_38, _short_circuit_499, finch_size(_active_24, 0), finch_size(__G_L_10_T_44, 0))
                        _active_24 = glam_release!(_active_24, glam_args)
                        _short_circuit_499 = glam_release!(_short_circuit_499, glam_args)
                    else
                        _push_pull_condition_50 = glam_release!(_push_pull_condition_50, glam_args)
                        _active_result_38 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_10, 1), ))
                        (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_result_38, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_6f97170944d54f82b5a34dd790cf7773(_active_24, _G_L_10, __D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _active_result_38, finch_size(_active_24, 0), finch_size(_G_L_10, 1))
                        _active_24 = glam_release!(_active_24, glam_args)
                    end
                    __active_result_38_stored_52 = glam_stored(_active_result_38)
                    _push_pull_degree_sum_53 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_55 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_56 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_57 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_result_38, _bucket_4, _delta_2, _hi_9, _lo_8, _push_pull_condition_57, _start_3, D, D_new, ) = kernel_f3f44a303f3545e3830050437033cb06(_D_masked_7, __G_L_10_degree_47, __active_result_38_stored_52, __G_L_10_T_44, _G_L_10, __D_bucket_6_prev_100, __D_masked_7_prev_23, _D_bucket_6, _G_H_13, _active_result_38, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _push_pull_degree_sum_53, _push_pull_cost_55, _push_pull_cost_56, _push_pull_condition_57, finch_size(_D_masked_7, 0))
                    __active_result_38_stored_52 = glam_release!(__active_result_38_stored_52, glam_args)
                    _push_pull_cost_55 = glam_release!(_push_pull_cost_55, glam_args)
                    _push_pull_cost_56 = glam_release!(_push_pull_cost_56, glam_args)
                    _push_pull_degree_sum_53 = glam_release!(_push_pull_degree_sum_53, glam_args)
                    if _push_pull_condition_57[]
                        _push_pull_condition_57 = glam_release!(_push_pull_condition_57, glam_args)
                        _D_new_new_36 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_38, 0), ))
                        _short_circuit_661 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_new_new_36, _G_H_13, _G_L_10, _active_result_38, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_abc2a7b35dc14c23a8cfa76f32efbbe4(_active_result_38, _D_masked_7, __G_L_10_T_44, __D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_degree_47, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _D_new_new_36, _short_circuit_661, finch_size(_active_result_38, 0), finch_size(_D_masked_7, 0))
                        _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                        _short_circuit_661 = glam_release!(_short_circuit_661, glam_args)
                    else
                        _push_pull_condition_57 = glam_release!(_push_pull_condition_57, glam_args)
                        _D_new_new_36 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_38, 0), ))
                        (__D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _D_new_new_36, _G_H_13, _G_L_10, _active_result_38, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_4d1bc8fb2a7b457fb2c9f026d96ab0dd(_active_result_38, _D_masked_7, _G_L_10, __D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _D_new_new_36, finch_size(_active_result_38, 0), finch_size(_D_masked_7, 0))
                        _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                    end
                    _D_new_merged_37 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_38, 0), ))
                    _changed_99 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(D_new, glam_args)
                    (__D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _changed_99, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_c56d6f589c404dc8ba20129391d45313(_active_result_38, _D_new_new_36, D_new, _D_bucket_6, __D_bucket_6_prev_100, __D_masked_7_prev_23, __G_L_10_T_44, __G_L_10_degree_47, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, _D_new_merged_37, _changed_99, finch_size(_active_result_38, 0), finch_size(_D_bucket_6, 0), finch_size(_D_new_merged_37, 0))
                    __D_bucket_6_prev_100 = glam_release!(__D_bucket_6_prev_100, glam_args)
                    _D_new_new_36 = glam_release!(_D_new_new_36, glam_args)
                    _active_result_38 = glam_release!(_active_result_38, glam_args)
                end
                _changed_99 = glam_release!(_changed_99, glam_args)
                break
            end
            _changed_102 = glam_release!(_changed_102, glam_args)
            _D_masked_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _remaining_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_20 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_masked_7_prev_25, _G_H_13, _G_L_10, _bucket_4, _condition_20, _delta_2, _start_3, D, D_new, ) = kernel_e39fae5813a7491687a437187e274c42(D, _D_bucket_6, _lo_8, _hi_9, _G_H_13, _bucket_4, _start_3, _delta_2, _G_L_10, _D_masked_7, D_new, _remaining_5, _condition_20, finch_size(D, 0), finch_size(_D_bucket_6, 0), finch_size(_G_H_13, 1), finch_size(_D_masked_7, 0), finch_size(D_new, 0))
            _D_bucket_6 = glam_release!(_D_bucket_6, glam_args)
            _hi_9 = glam_release!(_hi_9, glam_args)
            _lo_8 = glam_release!(_lo_8, glam_args)
            _remaining_5 = glam_release!(_remaining_5, glam_args)
            __G_L_10_T_58 = glam_transpose(_G_L_10)
            __G_L_10_degree_60 = glam_out_degree(_G_L_10)
            __G_H_13_T_78 = glam_transpose(_G_H_13)
            __G_H_13_degree_81 = glam_out_degree(_G_H_13)
            while _condition_20[]
                _condition_20 = glam_release!(_condition_20, glam_args)
                _lo_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_6 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _init_arg_110 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _init_arg_110, _lo_8, _start_3, D, D_new, ) = kernel_42638fd71b80444487fe84c076cfbc7a(_start_3, _bucket_4, _delta_2, D, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, D_new, _lo_8, _hi_9, _D_bucket_6, _init_arg_110, finch_size(D, 0))
                _init_arg_110 = glam_release!(_init_arg_110, glam_args)
                _changed_108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _changed_108, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_13735ff7057a48119cbbce83b305096a(__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _changed_108)
                while _changed_108[]
                    _changed_108 = glam_release!(_changed_108, glam_args)
                    _D_masked_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    __D_masked_7_prev_23 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _push_pull_degree_sum_59 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_61 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_62 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_63 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _push_pull_condition_63, _start_3, D, ) = kernel_32354a32c6fc40bdbffa7df9cc9aa448(_D_bucket_6, D, _lo_8, _hi_9, __G_L_10_degree_60, __G_L_10_T_58, _G_L_10, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, _G_H_13, _bucket_4, _delta_2, _start_3, _D_masked_7, __D_masked_7_prev_23, _push_pull_degree_sum_59, _push_pull_cost_61, _push_pull_cost_62, _push_pull_condition_63, finch_size(D, 0), finch_size(_D_masked_7, 0))
                    _push_pull_cost_61 = glam_release!(_push_pull_cost_61, glam_args)
                    _push_pull_cost_62 = glam_release!(_push_pull_cost_62, glam_args)
                    _push_pull_degree_sum_59 = glam_release!(_push_pull_degree_sum_59, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                    if _push_pull_condition_63[]
                        _push_pull_condition_63 = glam_release!(_push_pull_condition_63, glam_args)
                        D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_L_10_T_58, 0), ))
                        _short_circuit_1025 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_44989746ce4940398c89ae15570efc62(_D_masked_7, __G_L_10_T_58, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _short_circuit_1025, finch_size(_D_masked_7, 0), finch_size(__G_L_10_T_58, 0))
                        _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                        _short_circuit_1025 = glam_release!(_short_circuit_1025, glam_args)
                    else
                        _push_pull_condition_63 = glam_release!(_push_pull_condition_63, glam_args)
                        D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_10, 1), ))
                        (__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_4bccf4677d7e4df280bdc6c7ae3701d8(_D_masked_7, _G_L_10, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, finch_size(_D_masked_7, 0), finch_size(_G_L_10, 1))
                        _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                    end
                    _init_arg_107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _init_arg_107, _lo_8, _start_3, D, D_new, ) = kernel_b50074edb45f49d0a173999a687b5f50(_D_bucket_6, D_new, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, _init_arg_107, finch_size(D_new, 0))
                    _init_arg_107 = glam_release!(_init_arg_107, glam_args)
                    _changed_105 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _changed_105, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_fa741b2b038247e1bbb6c8dfe926c1fb(__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _changed_105)
                    while _changed_105[]
                        _changed_105 = glam_release!(_changed_105, glam_args)
                        __D_bucket_6_prev_106 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_6, 0), ))
                        _D_masked_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_6, 0), ))
                        _active_24 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_bucket_6, 0), ))
                        (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_24, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_ae3033238ed14bd5b969f7f1611a0531(_D_bucket_6, _lo_8, _hi_9, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, __D_bucket_6_prev_106, _D_masked_7, _active_24, finch_size(_D_bucket_6, 0), finch_size(__D_masked_7_prev_23, 0), finch_size(_active_24, 0))
                        __active_24_stored_65 = glam_stored(_active_24)
                        _push_pull_degree_sum_66 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_68 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_69 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_70 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_24, _bucket_4, _delta_2, _hi_9, _lo_8, _push_pull_condition_70, _start_3, D, D_new, ) = kernel_5437a5b17c99425098cc532dcd5a614a(_active_24, __G_L_10_degree_60, __G_L_10_T_58, __active_24_stored_65, _G_L_10, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, _D_bucket_6, _D_masked_7, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _push_pull_degree_sum_66, _push_pull_cost_68, _push_pull_cost_69, _push_pull_condition_70, finch_size(_active_24, 0))
                        __active_24_stored_65 = glam_release!(__active_24_stored_65, glam_args)
                        _push_pull_cost_68 = glam_release!(_push_pull_cost_68, glam_args)
                        _push_pull_cost_69 = glam_release!(_push_pull_cost_69, glam_args)
                        _push_pull_degree_sum_66 = glam_release!(_push_pull_degree_sum_66, glam_args)
                        if _push_pull_condition_70[]
                            _push_pull_condition_70 = glam_release!(_push_pull_condition_70, glam_args)
                            _active_result_31 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_L_10_T_58, 0), ))
                            _short_circuit_1358 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_result_31, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_fda0636480114fd7a4ec2d146260790c(_active_24, __G_L_10_T_58, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _active_result_31, _short_circuit_1358, finch_size(_active_24, 0), finch_size(__G_L_10_T_58, 0))
                            _active_24 = glam_release!(_active_24, glam_args)
                            _short_circuit_1358 = glam_release!(_short_circuit_1358, glam_args)
                        else
                            _push_pull_condition_70 = glam_release!(_push_pull_condition_70, glam_args)
                            _active_result_31 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_10, 1), ))
                            (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_result_31, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_b198c7d901e24d479ece39faa2dc262f(_active_24, _G_L_10, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _active_result_31, finch_size(_active_24, 0), finch_size(_G_L_10, 1))
                            _active_24 = glam_release!(_active_24, glam_args)
                        end
                        __active_result_31_stored_72 = glam_stored(_active_result_31)
                        _push_pull_degree_sum_73 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_75 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_76 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_77 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_masked_7, _G_H_13, _G_L_10, _active_result_31, _bucket_4, _delta_2, _hi_9, _lo_8, _push_pull_condition_77, _start_3, D, D_new, ) = kernel_801e8abc8dfd47eaa023f3748a1e926b(_D_masked_7, __G_L_10_degree_60, __active_result_31_stored_72, __G_L_10_T_58, _G_L_10, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, _D_bucket_6, _G_H_13, _active_result_31, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _push_pull_degree_sum_73, _push_pull_cost_75, _push_pull_cost_76, _push_pull_condition_77, finch_size(_D_masked_7, 0))
                        __active_result_31_stored_72 = glam_release!(__active_result_31_stored_72, glam_args)
                        _push_pull_cost_75 = glam_release!(_push_pull_cost_75, glam_args)
                        _push_pull_cost_76 = glam_release!(_push_pull_cost_76, glam_args)
                        _push_pull_degree_sum_73 = glam_release!(_push_pull_degree_sum_73, glam_args)
                        if _push_pull_condition_77[]
                            _push_pull_condition_77 = glam_release!(_push_pull_condition_77, glam_args)
                            _D_new_new_29 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_31, 0), ))
                            _short_circuit_1550 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_new_new_29, _G_H_13, _G_L_10, _active_result_31, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_655a96acb04c4708a84eec9564d9ed9a(_active_result_31, _D_masked_7, __G_L_10_T_58, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _D_new_new_29, _short_circuit_1550, finch_size(_active_result_31, 0), finch_size(_D_masked_7, 0))
                            _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                            _short_circuit_1550 = glam_release!(_short_circuit_1550, glam_args)
                        else
                            _push_pull_condition_77 = glam_release!(_push_pull_condition_77, glam_args)
                            _D_new_new_29 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_31, 0), ))
                            (__D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _D_new_new_29, _G_H_13, _G_L_10, _active_result_31, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_8e87c45276634dcc9a70ed79d37c8798(_active_result_31, _D_masked_7, _G_L_10, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, _D_new_new_29, finch_size(_active_result_31, 0), finch_size(_D_masked_7, 0))
                            _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                        end
                        _D_new_merged_30 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_31, 0), ))
                        _changed_105 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(D_new, glam_args)
                        (__D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_bucket_6, _G_H_13, _G_L_10, _bucket_4, _changed_105, _delta_2, _hi_9, _lo_8, _start_3, D, D_new, ) = kernel_965f667fec7843de98af97b9e342c2d0(_active_result_31, _D_new_new_29, D_new, _D_bucket_6, __D_bucket_6_prev_106, __D_masked_7_prev_23, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _bucket_4, _delta_2, _hi_9, _lo_8, _start_3, D, _D_new_merged_30, _changed_105, finch_size(_active_result_31, 0), finch_size(_D_bucket_6, 0), finch_size(_D_new_merged_30, 0))
                        __D_bucket_6_prev_106 = glam_release!(__D_bucket_6_prev_106, glam_args)
                        _D_new_new_29 = glam_release!(_D_new_new_29, glam_args)
                        _active_result_31 = glam_release!(_active_result_31, glam_args)
                    end
                    _changed_105 = glam_release!(_changed_105, glam_args)
                    break
                end
                _changed_108 = glam_release!(_changed_108, glam_args)
                _D_masked_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _active_26 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_H_13, _G_L_10, _active_26, _bucket_4, _delta_2, _start_3, D, D_new, ) = kernel_b8fffe9e9afe48929f00dd85da2bfcf9(D, _D_bucket_6, _lo_8, _hi_9, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _bucket_4, _delta_2, _start_3, D_new, _D_masked_7, _active_26, finch_size(D, 0), finch_size(_D_bucket_6, 0), finch_size(__D_masked_7_prev_25, 0), finch_size(_active_26, 0))
                _D_bucket_6 = glam_release!(_D_bucket_6, glam_args)
                _hi_9 = glam_release!(_hi_9, glam_args)
                _lo_8 = glam_release!(_lo_8, glam_args)
                __active_26_stored_79 = glam_stored(_active_26)
                _push_pull_degree_sum_80 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_82 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_83 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_H_13, _G_L_10, _active_26, _bucket_4, _delta_2, _push_pull_condition_84, _start_3, D, D_new, ) = kernel_b8b5ca6bfb0747bcb8f59cc377a8ce3b(_active_26, __G_H_13_degree_81, __G_H_13_T_78, __active_26_stored_79, _G_H_13, __D_masked_7_prev_25, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, _push_pull_degree_sum_80, _push_pull_cost_82, _push_pull_cost_83, _push_pull_condition_84, finch_size(_active_26, 0))
                __active_26_stored_79 = glam_release!(__active_26_stored_79, glam_args)
                _push_pull_cost_82 = glam_release!(_push_pull_cost_82, glam_args)
                _push_pull_cost_83 = glam_release!(_push_pull_cost_83, glam_args)
                _push_pull_degree_sum_80 = glam_release!(_push_pull_degree_sum_80, glam_args)
                if _push_pull_condition_84[]
                    _push_pull_condition_84 = glam_release!(_push_pull_condition_84, glam_args)
                    _active_result_35 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_H_13_T_78, 0), ))
                    _short_circuit_1793 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_H_13, _G_L_10, _active_result_35, _bucket_4, _delta_2, _start_3, D, D_new, ) = kernel_0e8d0ee397ce4d08901a92752dbb39da(_active_26, __G_H_13_T_78, __D_masked_7_prev_25, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_H_13, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, _active_result_35, _short_circuit_1793, finch_size(_active_26, 0), finch_size(__G_H_13_T_78, 0))
                    _active_26 = glam_release!(_active_26, glam_args)
                    _short_circuit_1793 = glam_release!(_short_circuit_1793, glam_args)
                else
                    _push_pull_condition_84 = glam_release!(_push_pull_condition_84, glam_args)
                    _active_result_35 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_H_13, 1), ))
                    (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_H_13, _G_L_10, _active_result_35, _bucket_4, _delta_2, _start_3, D, D_new, ) = kernel_88a33fc20f62413aa9f2a59ab1e02897(_active_26, _G_H_13, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, _active_result_35, finch_size(_active_26, 0), finch_size(_G_H_13, 1))
                    _active_26 = glam_release!(_active_26, glam_args)
                end
                __active_result_35_stored_86 = glam_stored(_active_result_35)
                _push_pull_degree_sum_87 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_89 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_90 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_91 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_masked_7, _G_H_13, _G_L_10, _active_result_35, _bucket_4, _delta_2, _push_pull_condition_91, _start_3, D, D_new, ) = kernel_215b8b4522994642b1299ec1f90ed70a(_D_masked_7, __G_H_13_degree_81, __active_result_35_stored_86, __G_H_13_T_78, _G_H_13, __D_masked_7_prev_25, __G_L_10_T_58, __G_L_10_degree_60, _G_L_10, _active_result_35, _bucket_4, _delta_2, _start_3, D, D_new, _push_pull_degree_sum_87, _push_pull_cost_89, _push_pull_cost_90, _push_pull_condition_91, finch_size(_D_masked_7, 0))
                __active_result_35_stored_86 = glam_release!(__active_result_35_stored_86, glam_args)
                _push_pull_cost_89 = glam_release!(_push_pull_cost_89, glam_args)
                _push_pull_cost_90 = glam_release!(_push_pull_cost_90, glam_args)
                _push_pull_degree_sum_87 = glam_release!(_push_pull_degree_sum_87, glam_args)
                if _push_pull_condition_91[]
                    _push_pull_condition_91 = glam_release!(_push_pull_condition_91, glam_args)
                    _D_new_new_33 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_35, 0), ))
                    _short_circuit_1946 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_new_new_33, _G_H_13, _G_L_10, _active_result_35, _bucket_4, _delta_2, _start_3, D, D_new, ) = kernel_dcc5381657d9410ca6d155d5cc15c8a4(_active_result_35, _D_masked_7, __G_H_13_T_78, __D_masked_7_prev_25, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, _D_new_new_33, _short_circuit_1946, finch_size(_active_result_35, 0), finch_size(_D_masked_7, 0))
                    _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                    _short_circuit_1946 = glam_release!(_short_circuit_1946, glam_args)
                else
                    _push_pull_condition_91 = glam_release!(_push_pull_condition_91, glam_args)
                    _D_new_new_33 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_35, 0), ))
                    (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _D_new_new_33, _G_H_13, _G_L_10, _active_result_35, _bucket_4, _delta_2, _start_3, D, D_new, ) = kernel_67e9d4b46d694c649f37abc846d30709(_active_result_35, _D_masked_7, _G_H_13, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_L_10, _bucket_4, _delta_2, _start_3, D, D_new, _D_new_new_33, finch_size(_active_result_35, 0), finch_size(_D_masked_7, 0))
                    _D_masked_7 = glam_release!(_D_masked_7, glam_args)
                end
                _D_new_merged_34 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_35, 0), ))
                _remaining_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (__D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _bucket_4, _condition_20, _delta_2, _start_3, D, D_new, ) = kernel_bcd9233737b04913b23e98ced2275984(_active_result_35, _D_new_new_33, D_new, D, _bucket_4, _start_3, _delta_2, __D_masked_7_prev_25, __G_H_13_T_78, __G_H_13_degree_81, __G_L_10_T_58, __G_L_10_degree_60, _G_H_13, _G_L_10, _D_new_merged_34, _remaining_5, _condition_20, finch_size(_active_result_35, 0), finch_size(D, 0), finch_size(_D_new_merged_34, 0))
                _D_new_new_33 = glam_release!(_D_new_new_33, glam_args)
                _active_result_35 = glam_release!(_active_result_35, glam_args)
                _remaining_5 = glam_release!(_remaining_5, glam_args)
            end
            _condition_20 = glam_release!(_condition_20, glam_args)
            break
        end
        _condition_20 = glam_release!(_condition_20, glam_args)
        _G_H_13 = glam_release!(_G_H_13, glam_args)
        _G_L_10 = glam_release!(_G_L_10, glam_args)
        _bucket_4 = glam_release!(_bucket_4, glam_args)
        _delta_2 = glam_release!(_delta_2, glam_args)
        _start_3 = glam_release!(_start_3, glam_args)
    else
        _condition_22 = glam_release!(_condition_22, glam_args)
        _init_arg_116 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_116, D, G, ) = kernel_cce4b34afbd14235ad24d49e758149c1(D, G, _init_arg_116)
        _init_arg_116 = glam_release!(_init_arg_116, glam_args)
        _changed_114 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_114, D, G, ) = kernel_2a718e0ce6b6467ea28a7d3ea4d164d6(D, G, _changed_114)
        while _changed_114[]
            _changed_114 = glam_release!(_changed_114, glam_args)
            _D_prev_27 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            (_D_prev_27, D, D_new, G, ) = kernel_93f17a03073b48a989b9f045e74e3338(D, G, _D_prev_27, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _G_T_92 = glam_transpose(G)
            _G_degree_95 = glam_out_degree(G)
            _init_arg_113 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_27, _G_T_92, _G_degree_95, _init_arg_113, D, D_new, G, ) = kernel_0e59bdb01d96466fbc7e8658111ce1ab(D, _D_prev_27, _G_T_92, _G_degree_95, D_new, G, _init_arg_113)
            _init_arg_113 = glam_release!(_init_arg_113, glam_args)
            _changed_111 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_27, _G_T_92, _G_degree_95, _changed_111, D, D_new, G, ) = kernel_6ef741e965a648b98c7ee925375f2239(_D_prev_27, _G_T_92, _G_degree_95, D, D_new, G, _changed_111)
            while _changed_111[]
                _changed_111 = glam_release!(_changed_111, glam_args)
                _D_prev_112 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _active_28 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                (_D_prev_112, _D_prev_27, _G_T_92, _G_degree_95, _active_28, D, D_new, G, ) = kernel_c578cbe593ba4cd892938aca910548b6(D, _D_prev_27, _G_T_92, _G_degree_95, D_new, G, _D_prev_112, _active_28, finch_size(D, 0), finch_size(_D_prev_27, 0), finch_size(_active_28, 0))
                __active_28_stored_93 = glam_stored(_active_28)
                _push_pull_degree_sum_94 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_96 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_97 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_98 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_112, _D_prev_27, _G_T_92, _G_degree_95, _active_28, _push_pull_condition_98, D, D_new, G, ) = kernel_3dd32212dc6e42ad966ea10811a3ee54(_active_28, D, _G_degree_95, _G_T_92, __active_28_stored_93, G, _D_prev_112, _D_prev_27, D_new, _push_pull_degree_sum_94, _push_pull_cost_96, _push_pull_cost_97, _push_pull_condition_98, finch_size(_active_28, 0))
                __active_28_stored_93 = glam_release!(__active_28_stored_93, glam_args)
                _push_pull_cost_96 = glam_release!(_push_pull_cost_96, glam_args)
                _push_pull_cost_97 = glam_release!(_push_pull_cost_97, glam_args)
                _push_pull_degree_sum_94 = glam_release!(_push_pull_degree_sum_94, glam_args)
                if _push_pull_condition_98[]
                    _push_pull_condition_98 = glam_release!(_push_pull_condition_98, glam_args)
                    _D_new_new_41 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_92, 0), ))
                    _short_circuit_2234 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_new_new_41, _D_prev_112, _D_prev_27, _G_T_92, _G_degree_95, D, D_new, G, ) = kernel_e16f7fd3c5e94118b8283856ff58529a(_active_28, D, _G_T_92, _D_prev_112, _D_prev_27, _G_degree_95, D_new, G, _D_new_new_41, _short_circuit_2234, finch_size(_active_28, 0), finch_size(_G_T_92, 0))
                    _active_28 = glam_release!(_active_28, glam_args)
                    _short_circuit_2234 = glam_release!(_short_circuit_2234, glam_args)
                else
                    _push_pull_condition_98 = glam_release!(_push_pull_condition_98, glam_args)
                    _D_new_new_41 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (_D_new_new_41, _D_prev_112, _D_prev_27, _G_T_92, _G_degree_95, D, D_new, G, ) = kernel_40bbbde83d55475986a41c4ff2376aaa(_active_28, D, G, _D_prev_112, _D_prev_27, _G_T_92, _G_degree_95, D_new, _D_new_new_41, finch_size(_active_28, 0), finch_size(G, 1))
                    _active_28 = glam_release!(_active_28, glam_args)
                end
                _D_new_merged_42 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D_new, 0), ))
                _changed_111 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_27, _G_T_92, _G_degree_95, _changed_111, D, D_new, G, ) = kernel_ba078aa8ca6647529027d79568f38dad(D_new, _D_new_new_41, D, _D_prev_112, _D_prev_27, _G_T_92, _G_degree_95, G, _D_new_merged_42, _changed_111, finch_size(D_new, 0), finch_size(D, 0), finch_size(_D_new_merged_42, 0))
                _D_new_new_41 = glam_release!(_D_new_new_41, glam_args)
                _D_prev_112 = glam_release!(_D_prev_112, glam_args)
            end
            _changed_111 = glam_release!(_changed_111, glam_args)
            break
        end
        _changed_114 = glam_release!(_changed_114, glam_args)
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
