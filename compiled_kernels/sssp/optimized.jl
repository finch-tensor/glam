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
    Finch.@finch_kernel function kernel_9e55c2fdf1d34b57ae19d91ef62298d4(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#23 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#24 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#24, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_5a0f86f226fa4c5e99a435a39948142f(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#18 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#5 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#14, #G_L#11, #bucket#4, #condition#22, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_de038ae77d5d456ebebc64a201dd4353(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#7, #G_H#14, #G_L#11, #bucket#4, #condition#17, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_f42cb19c6a984d37afd905b0a2c3ccd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 4
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#17, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_bffb07f7593143d29288a77ab2897df1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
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

# block kernel 5
# arguments: ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##G_L#11_T#46, ##G_L#11_degree#49, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active#26, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_d1a5e1d8aa42460c95d5ffd78275fc92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25)
        v13 .= Inf
        for v26 = 1:v14
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),0,Inf),Inf)
                v13[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),0,Inf)
            end
        end
        for v27 = 1:v25
            if !isequal(v13[Finch.follow(v27)],Inf)
                v0[v27] := v1[v27]
            end
        end
        return v0,v2,v3,v1,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 6
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26_stored#47 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#48 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#50 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#51 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#52 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##G_L#11_T#46, ##G_L#11_degree#49, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active#26, #bucket#4, #delta#2, #hi#10, #lo#9, #push_pull_condition#52, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
    Finch.@finch_kernel function kernel_ec856837974e498b80f0ac4b8ed0d7fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= 0.0
        for v31 = 1:v19
            v15[] += ifelse(!isequal(v0[v31],Inf),v1[v31],0.0)
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v15[] / max(min(v3[],finch_size(v4,0)),1)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v5,v2,v1,v6,v7,v8,v4,v0,v9,v10,v11,v12,v18,v13,v14
    end
end)

# block kernel 7
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#379 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#25, ##G_L#11_T#46, ##G_L#11_degree#49, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#40, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_42e9c8b119f248e6b37d58b8723a082d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v29 = 1:v17
            v15 .= Inf
            for v30 = 1:v16
                v15[] <<min>>= (v0[Finch.follow(v30)] + v1[v30,v29])
            end
            if !isequal(v15[],Inf)
                v14[v29] <<min>>= v15[]
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 8
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##G_L#11_T#46, ##G_L#11_degree#49, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#40, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_fcd9c992f00242e297a777f6e4944dac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v28 = 1:v15
            if !isequal(v0[v28],Inf)
                for v29 = 1:v17
                    if !isequal((v0[v28] + v1[v29,v28]),Inf)
                        v14[v29] <<min>>= (v0[v28] + v1[v29,v28])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 9
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#40_stored#54 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_stored#55 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#56 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#58 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#59 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#60 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##G_L#11_T#46, ##G_L#11_degree#49, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#40, #bucket#4, #delta#2, #hi#10, #lo#9, #push_pull_condition#60, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_bdb4e7345d43457cbc24649020cffedd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
        return v6,v3,v1,v0,v7,v8,v5,v9,v10,v11,v12,v13,v19,v14,v15
    end
end)

# block kernel 10
# arguments: #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#525 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#25, ##D_reached#8_new#38, ##G_L#11_T#46, ##G_L#11_degree#49, #D_reached#8, #G_H#14, #G_L#11, #active_result#40, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_727597ea740641c0828499c8f5546194(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v29 = 1:v16
            if !isequal(v0[v29],Inf)
                v15 .= Inf
                for v30 = 1:v17
                    v15[] <<min>>= (ifelse(!isequal(v0[v29],Inf),0,Inf) + v1[v30] + v2[v30,v29])
                end
                if !isequal(v15[],Inf)
                    v14[v29] <<min>>= v15[]
                end
            end
        end
        return v3,v14,v2,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 11
# arguments: #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##D_reached#8_new#38, ##G_L#11_T#46, ##G_L#11_degree#49, #D_reached#8, #G_H#14, #G_L#11, #active_result#40, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_dcb6ea4b277f410ebc5774827f846330(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v28 = 1:v16
            if !isequal(v1[v28],Inf)
                for v29 = 1:v15
                    if !isequal((ifelse(!isequal(v0[Finch.follow(v29)],Inf),0,Inf) + v1[v28] + v2[v29,v28]),Inf)
                        v14[v29] <<min>>= (ifelse(!isequal(v0[Finch.follow(v29)],Inf),0,Inf) + v1[v28] + v2[v29,v28])
                    end
                end
            end
        end
        return v3,v14,v4,v5,v6,v7,v2,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 12
# arguments: #active_result#40 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#46 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#49 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#8_merged#39 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##G_L#11_T#46, ##G_L#11_degree#49, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#17, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_76722facb09e4d289958236ce74371ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v31)
        v14 .= Inf
        for v32 = 1:v18
            if !isequal(ifelse(!isequal(v0[v32],Inf),v1[v32],v2[v32]),Inf)
                v14[v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v32],Inf),v1[v32],v2[v32])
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
        return v6,v7,v8,v15,v14,v9,v10,v11,v17,v12,v4,v3,v13,v5
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#5 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#27, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#22, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1770ebf0e3e3487382cd07a34a4ebbd0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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

# block kernel 14
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#17, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_b21af21e9d5f43c4a3998b94b9d382c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v31 = 1:v17
            if !isequal(ifelse(Finch.and((v3[v31] >= v12[]),(v3[v31] < v13[])),v3[v31],Inf),Inf)
                v14[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v31] >= v12[]),(v3[v31] < v13[])),v3[v31],Inf)
            end
        end
        v15 .= 0
        for v32 = 1:v30
            v15[] += !isequal(v14[v32],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v7,v8,v14,v9,v10,v11,v1,v16,v2,v13,v12,v0,v3
    end
end)

# block kernel 15
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #G_H#14, #G_L#11, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_a592186b7200400681eeaadcbd182e48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v29 = 1:v15
            if !isequal(v0[v29],Inf)
                v14[v29] <<Finch.initwrite(Inf)>>= v0[v29]
            end
        end
        return v14,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 16
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_stored#62 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#63 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#65 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#67 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #G_H#14, #G_L#11, #bucket#4, #delta#2, #hi#10, #lo#9, #push_pull_condition#67, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_2d204a9b099f467a856a82ba635c8523(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        for v34 = 1:v20
            v16[] += ifelse(!isequal(v0[v34],Inf),v1[v34],0.0)
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v16[] / max(min(v3[],finch_size(v4,0)),1)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v5,v6,v7,v8,v2,v1,v0,v9,v4,v10,v11,v12,v13,v19,v14,v15
    end
end)

# block kernel 17
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#872 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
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
    Finch.@finch_kernel function kernel_3c6ee9be0d4643298ed0135999eb9fcc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        for v32 = 1:v18
            v16 .= Inf
            for v33 = 1:v17
                v16[] <<min>>= (v0[v33] + v1[v33,v32])
            end
            if !isequal(v16[],Inf)
                v15[v32] <<min>>= v16[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 18
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d0de025c45cb4af8a897cb4e828c20dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v31 = 1:v16
            if !isequal(v0[v31],Inf)
                for v32 = 1:v18
                    if !isequal((v0[v31] + v1[v32,v31]),Inf)
                        v15[v32] <<min>>= (v0[v31] + v1[v32,v31])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v15,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 19
# arguments: #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#17, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_d6c4ded182614bc6ac8e3e363a56dc90(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32)
        v15 .= Inf
        for v33 = 1:v18
            if !isequal(ifelse(Finch.and(Finch.and((v0[v33] >= v1[]),(v0[v33] < v2[])),!isequal(min(v0[v33],v3[v33]),v3[v33])),v0[v33],Inf),Inf)
                v15[v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v33] >= v1[]),(v0[v33] < v2[])),!isequal(min(v0[v33],v3[v33]),v3[v33])),v0[v33],Inf)
            end
        end
        for v34 = 1:v18
            v3[v34] <<min>>= v0[v34]
        end
        v16 .= 0
        for v35 = 1:v32
            v16[] += !isequal(v15[v35],Inf)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v15,v0,v10,v11,v12,v17,v13,v2,v1,v14,v3
    end
end)

# block kernel 20
# arguments: ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active#26, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v32 = 1
    Finch.@finch_kernel function kernel_ab00a3daa1cc48a0a1f78d8e49dbfba8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v32)
        v16 .= Inf
        for v33 = 1:v17
            if !isequal(ifelse(!isequal(v0[v33],v1[v33]),0,Inf),Inf)
                v16[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],v1[v33]),0,Inf)
            end
        end
        for v34 = 1:v32
            if !isequal(v16[Finch.follow(v34)],Inf)
                v0[v34] := v1[v34]
            end
        end
        return v0,v2,v3,v4,v5,v6,v1,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 21
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26_stored#69 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#72 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#74 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active#26, #bucket#4, #delta#2, #hi#10, #lo#9, #push_pull_condition#74, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_e07a7168beb44de3a534ecfd9b5d4256(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        for v38 = 1:v22
            v18[] += ifelse(!isequal(v0[v38],Inf),v1[v38],0.0)
        end
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v18[] / max(min(v3[],finch_size(v4,0)),1)))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v5,v6,v7,v8,v2,v1,v9,v10,v11,v4,v0,v12,v13,v14,v15,v21,v16,v17
    end
end)

# block kernel 22
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1140 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#33, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_daff95846b764651808ea6393c711f4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= Inf
        for v36 = 1:v20
            v18 .= Inf
            for v37 = 1:v19
                v18[] <<min>>= (v0[Finch.follow(v37)] + v1[v37,v36])
            end
            if !isequal(v18[],Inf)
                v17[v36] <<min>>= v18[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 23
# arguments: #active#26 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#33, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_c6933101c94c4c24a41724204fc42913(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v17 .= Inf
        for v35 = 1:v18
            if !isequal(v0[v35],Inf)
                for v36 = 1:v20
                    if !isequal((v0[v35] + v1[v36,v35]),Inf)
                        v17[v36] <<min>>= (v0[v35] + v1[v36,v35])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 24
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#33_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#80 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#82 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#33, #bucket#4, #delta#2, #hi#10, #lo#9, #push_pull_condition#82, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
    Finch.@finch_kernel function kernel_11e7e3cfe7b44f7ebbbb2596ef46dffa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        for v39 = 1:v23
            v19[] += ifelse(!isequal(v0[v39],Inf),v1[v39],0.0)
        end
        v20 .= 0
        v20[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v19[] / max(min(v4[],finch_size(v5,0)),1))))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v1,v0,v10,v11,v5,v12,v13,v14,v15,v16,v22,v17,v18
    end
end)

# block kernel 25
# arguments: #active_result#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1316 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##D_reached#8_new#31, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #active_result#33, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_9e9da4da43344dc494433303fbc41d39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= Inf
        for v36 = 1:v19
            if !isequal(v0[v36],Inf)
                v18 .= Inf
                for v37 = 1:v20
                    v18[] <<min>>= (ifelse(!isequal(v0[v36],Inf),0,Inf) + v1[v37] + v2[v37,v36])
                end
                if !isequal(v18[],Inf)
                    v17[v36] <<min>>= v18[]
                end
            end
        end
        return v3,v4,v17,v5,v6,v2,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 26
# arguments: #active_result#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##D_reached#8_new#31, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #active_result#33, #bucket#4, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8d5a5740a9364002b86c0913b3e2ea15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= Inf
        for v35 = 1:v19
            if !isequal(v1[v35],Inf)
                for v36 = 1:v18
                    if !isequal((ifelse(!isequal(v0[Finch.follow(v36)],Inf),0,Inf) + v1[v35] + v2[v36,v35]),Inf)
                        v17[v36] <<min>>= (ifelse(!isequal(v0[Finch.follow(v36)],Inf),0,Inf) + v1[v35] + v2[v36,v35])
                    end
                end
            end
        end
        return v3,v4,v17,v5,v6,v7,v8,v9,v10,v2,v0,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 27
# arguments: #active_result#33 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#31 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#25 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#8_merged#32 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #count#6 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#25, ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#17, #delta#2, #hi#10, #lo#9, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_8e0490c0622448e08663b73fd0db19eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v37,v38)
        v17 .= Inf
        for v39 = 1:v21
            if !isequal(ifelse(!isequal(v0[v39],Inf),v1[v39],v2[v39]),Inf)
                v17[v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v39],Inf),v1[v39],v2[v39])
            end
        end
        v18 .= Inf
        for v40 = 1:v37
            if !isequal(ifelse(Finch.and(Finch.and((v17[v40] >= v3[]),(v17[v40] < v4[])),!isequal(min(v17[v40],v5[v40]),v5[v40])),v17[v40],Inf),Inf)
                v18[v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v17[v40] >= v3[]),(v17[v40] < v4[])),!isequal(min(v17[v40],v5[v40]),v5[v40])),v17[v40],Inf)
            end
        end
        for v41 = 1:v37
            v5[v41] <<min>>= v17[v41]
        end
        v19 .= 0
        for v42 = 1:v38
            v19[] += !isequal(v18[v42],Inf)
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v6,v7,v8,v9,v10,v11,v18,v17,v12,v13,v14,v20,v15,v4,v3,v16,v5
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active#28, #bucket#4, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v17 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_701a7bc9311245f6b2fdf2981839331f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30)
        v14 .= Inf
        for v31 = 1:v16
            if !isequal(ifelse(Finch.and((v0[v31] >= v1[]),(v0[v31] < v2[])),v0[v31],Inf),Inf)
                v14[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31] >= v1[]),(v0[v31] < v2[])),v0[v31],Inf)
            end
        end
        v15 .= Inf
        for v32 = 1:v17
            if !isequal(ifelse(!isequal(v3[v32],v14[v32]),0,Inf),Inf)
                v15[v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v32],v14[v32]),0,Inf)
            end
        end
        for v33 = 1:v30
            if !isequal(v15[Finch.follow(v33)],Inf)
                v3[v33] := v14[v33]
            end
        end
        return v3,v4,v5,v6,v7,v14,v8,v9,v10,v15,v11,v12,v13,v0
    end
end)

# block kernel 29
# arguments: #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28_stored#84 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#85 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#89 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active#28, #bucket#4, #delta#2, #push_pull_condition#89, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
    Finch.@finch_kernel function kernel_117f01d04cc14fb5be10d0f63db155c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
        return v5,v2,v1,v6,v7,v8,v9,v4,v10,v0,v11,v12,v18,v13,v14
    end
end)

# block kernel 30
# arguments: #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1547 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#37, #bucket#4, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c14b32208b8546179eb0c8ccd89ef832(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v14,v10,v11,v12,v13
    end
end)

# block kernel 31
# arguments: #active#28 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#37, #bucket#4, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_df0284166d474b5c83fb4cfb00395e82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v14,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#37_stored#91 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_stored#92 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#95 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#97 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_frontier#7, #D_reached#8, #G_H#14, #G_L#11, #active_result#37, #bucket#4, #delta#2, #push_pull_condition#97, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
    Finch.@finch_kernel function kernel_73e7e7f246434955a31c029c10d880f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        for v35 = 1:v20
            v16[] += ifelse(!isequal(v0[v35],Inf),v1[v35],0.0)
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v16[] / max(min(v4[],finch_size(v5,0)),1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v6,v3,v1,v7,v8,v0,v9,v5,v10,v11,v12,v13,v19,v14,v15
    end
end)

# block kernel 33
# arguments: #active_result#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1702 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#7_prev#27, ##D_reached#8_new#35, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #active_result#37, #bucket#4, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_77dc4a19efa245f28e2c0fae97594bc7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v32 = 1:v16
            if !isequal(v0[v32],Inf)
                v15 .= Inf
                for v33 = 1:v17
                    v15[] <<min>>= (ifelse(!isequal(v0[v32],Inf),0,Inf) + v1[v33] + v2[v33,v32])
                end
                if !isequal(v15[],Inf)
                    v14[v32] <<min>>= v15[]
                end
            end
        end
        return v3,v14,v2,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13
    end
end)

# block kernel 34
# arguments: #active_result#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#7 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#7_prev#27, ##D_reached#8_new#35, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #active_result#37, #bucket#4, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_ce4e564d04a74e6888bb0c67f66d46b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v31 = 1:v16
            if !isequal(v1[v31],Inf)
                for v32 = 1:v15
                    if !isequal((ifelse(!isequal(v0[Finch.follow(v32)],Inf),0,Inf) + v1[v31] + v2[v32,v31]),Inf)
                        v14[v32] <<min>>= (ifelse(!isequal(v0[Finch.follow(v32)],Inf),0,Inf) + v1[v31] + v2[v32,v31])
                    end
                end
            end
        end
        return v3,v14,v4,v5,v6,v7,v8,v2,v9,v0,v10,v11,v12,v13
    end
end)

# block kernel 35
# arguments: #active_result#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#8_new#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#8 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#4 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#7_prev#27 :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=inf))), ##G_H#14_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#14_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#11_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#11_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#8_merged#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#5 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#7_prev#27, ##G_H#14_T#83, ##G_H#14_degree#86, ##G_L#11_T#61, ##G_L#11_degree#64, #D_reached#8, #G_H#14, #G_L#11, #bucket#4, #condition#22, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v20 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_49fd1228318146a492a4276430f4762e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v32)
        v14 .= Inf
        for v33 = 1:v17
            if !isequal(ifelse(!isequal(v0[v33],Inf),v1[v33],v2[v33]),Inf)
                v14[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],Inf),v1[v33],v2[v33])
            end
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
        return v7,v8,v9,v10,v11,v14,v12,v13,v4,v16,v6,v5,v3
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#110 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#110, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_80c8450c14a048719bf9d99ae1bd51b1(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#108, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_02779243f3c941fc946bf5137944ecf2(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 38
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#29, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_5f58dfb0fe8e4a969a399009c6918627(v0,v1,v2,v3,v4,v6,v8)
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

# block kernel 39
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#107 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#29, #G_T#98, #G_degree#101, #init_arg#107, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e57eda0b65fa4ea994c9326b2b3dbe62(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v0,v4,v5
    end
end)

# block kernel 40
# arguments: #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#105 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#29, #G_T#98, #G_degree#101, #changed#105, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c599c651e2964f9bb3de22daed4ef7ce(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#30 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#106, #D_prev#29, #G_T#98, #G_degree#101, #active#30, D, D_new, G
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
    Finch.@finch_kernel function kernel_f3e94d3bd31f4661beb5cf12dd05052e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v17)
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

# block kernel 42
# arguments: #active#30 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30_stored#99 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#102 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#106, #D_prev#29, #G_T#98, #G_degree#101, #active#30, #push_pull_condition#104, D, D_new, G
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
    Finch.@finch_kernel function kernel_799ab29284254fd39801b3a0722e8a58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 43
# arguments: #active#30 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#43 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1990 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_new_new#43, #D_prev#106, #D_prev#29, #G_T#98, #G_degree#101, D, D_new, G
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
    Finch.@finch_kernel function kernel_1349566ddaba4b61b07da992b4877383(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 44
# arguments: #active#30 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#43 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_new_new#43, #D_prev#106, #D_prev#29, #G_T#98, #G_degree#101, D, D_new, G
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
    Finch.@finch_kernel function kernel_299a75ef4264454ea899284632640491(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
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

# block kernel 45
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#43 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#29 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#44 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#105 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#29, #G_T#98, #G_degree#101, #changed#105, D, D_new, G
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
    Finch.@finch_kernel function kernel_1a6e59a0776c4684a7925499c8c92954(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v20)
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
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d1, Finch.PlusOneVector(zeros(Int64, 2)), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))

function sssp(G, source)
    local _init_arg_0, D, _ok_23, _condition_24, _total_18, _count_19, _delta_2, _G_L_11, _G_H_14, _start_3, _bucket_4, _remaining_5, _condition_22, _lo_9, _hi_10, _D_frontier_7, _count_6, _condition_17, __D_frontier_7_prev_25, _D_reached_8, __G_L_11_T_46, __G_L_11_degree_49, _active_26, __active_26_stored_47, _push_pull_degree_sum_48, _push_pull_cost_50, _push_pull_cost_51, _push_pull_condition_52, _active_result_40, _short_circuit_379, __active_result_40_stored_54, __D_frontier_7_stored_55, _push_pull_degree_sum_56, _push_pull_cost_58, _push_pull_cost_59, _push_pull_condition_60, __D_reached_8_new_38, _short_circuit_525, __D_reached_8_merged_39, __D_frontier_7_prev_27, __G_L_11_T_61, __G_L_11_degree_64, __G_H_14_T_83, __G_H_14_degree_86, __D_frontier_7_stored_62, _push_pull_degree_sum_63, _push_pull_cost_65, _push_pull_cost_66, _push_pull_condition_67, _short_circuit_872, __active_26_stored_69, _push_pull_degree_sum_70, _push_pull_cost_72, _push_pull_cost_73, _push_pull_condition_74, _active_result_33, _short_circuit_1140, __active_result_33_stored_76, __D_frontier_7_stored_77, _push_pull_degree_sum_78, _push_pull_cost_80, _push_pull_cost_81, _push_pull_condition_82, __D_reached_8_new_31, _short_circuit_1316, __D_reached_8_merged_32, _active_28, __active_28_stored_84, _push_pull_degree_sum_85, _push_pull_cost_87, _push_pull_cost_88, _push_pull_condition_89, _active_result_37, _short_circuit_1547, __active_result_37_stored_91, __D_frontier_7_stored_92, _push_pull_degree_sum_93, _push_pull_cost_95, _push_pull_cost_96, _push_pull_condition_97, __D_reached_8_new_35, _short_circuit_1702, __D_reached_8_merged_36, _init_arg_110, _changed_108, _D_prev_29, D_new, _G_T_98, _G_degree_101, _init_arg_107, _changed_105, _D_prev_106, _active_30, __active_30_stored_99, _push_pull_degree_sum_100, _push_pull_cost_102, _push_pull_cost_103, _push_pull_condition_104, _D_new_new_43, _short_circuit_1990, _D_new_merged_44
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_9e55c2fdf1d34b57ae19d91ef62298d4(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _ok_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_24 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_24, D, G, ) = kernel_5a0f86f226fa4c5e99a435a39948142f(D, source, G, _ok_23, _condition_24, finch_size(G, 0), finch_size(G, 1))
    _ok_23 = glam_release!(_ok_23, glam_args)
    if _condition_24[]
        _condition_24 = glam_release!(_condition_24, glam_args)
        _total_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_L_11 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _G_H_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _start_3 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _bucket_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _remaining_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_G_H_14, _G_L_11, _bucket_4, _condition_22, _delta_2, _start_3, D, ) = kernel_de038ae77d5d456ebebc64a201dd4353(G, D, _total_18, _count_19, _delta_2, _G_L_11, _G_H_14, _start_3, _bucket_4, _remaining_5, _condition_22, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_19 = glam_release!(_count_19, glam_args)
        _remaining_5 = glam_release!(_remaining_5, glam_args)
        _total_18 = glam_release!(_total_18, glam_args)
        while _condition_22[]
            _condition_22 = glam_release!(_condition_22, glam_args)
            _lo_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _hi_10 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_17 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_frontier_7, _G_H_14, _G_L_11, _bucket_4, _condition_17, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_f42cb19c6a984d37afd905b0a2c3ccd8(_start_3, _bucket_4, _delta_2, D, _G_H_14, _G_L_11, _lo_9, _hi_10, _D_frontier_7, _count_6, _condition_17, finch_size(D, 0), finch_size(_D_frontier_7, 0))
            _count_6 = glam_release!(_count_6, glam_args)
            while _condition_17[]
                _condition_17 = glam_release!(_condition_17, glam_args)
                __D_frontier_7_prev_25 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_7, 0), ))
                _D_reached_8 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_7, 0), ))
                _count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_17 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_frontier_7_prev_25, _D_frontier_7 = _D_frontier_7, __D_frontier_7_prev_25
                (__D_frontier_7_prev_25, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_17, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_bffb07f7593143d29288a77ab2897df1(_D_frontier_7, _G_L_11, _lo_9, _hi_10, D, _G_H_14, _bucket_4, _delta_2, _start_3, __D_frontier_7_prev_25, _D_reached_8, _count_6, _condition_17, finch_size(_D_frontier_7, 0), finch_size(_G_L_11, 1), finch_size(__D_frontier_7_prev_25, 0), finch_size(_D_reached_8, 0))
                _count_6 = glam_release!(_count_6, glam_args)
                __G_L_11_T_46 = glam_transpose(_G_L_11)
                __G_L_11_degree_49 = glam_out_degree(_G_L_11)
                while _condition_17[]
                    _condition_17 = glam_release!(_condition_17, glam_args)
                    _active_26 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_7_prev_25, 0), ))
                    (__D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_26, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_d1a5e1d8aa42460c95d5ffd78275fc92(__D_frontier_7_prev_25, _D_frontier_7, __G_L_11_T_46, __G_L_11_degree_49, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _active_26, finch_size(__D_frontier_7_prev_25, 0), finch_size(_active_26, 0))
                    __active_26_stored_47 = glam_stored(_active_26)
                    _push_pull_degree_sum_48 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_50 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_51 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_52 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_26, _bucket_4, _delta_2, _hi_10, _lo_9, _push_pull_condition_52, _start_3, D, ) = kernel_ec856837974e498b80f0ac4b8ed0d7fb(_active_26, __G_L_11_degree_49, __G_L_11_T_46, __active_26_stored_47, _G_L_11, __D_frontier_7_prev_25, _D_frontier_7, _D_reached_8, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _push_pull_degree_sum_48, _push_pull_cost_50, _push_pull_cost_51, _push_pull_condition_52, finch_size(_active_26, 0))
                    __active_26_stored_47 = glam_release!(__active_26_stored_47, glam_args)
                    _push_pull_cost_50 = glam_release!(_push_pull_cost_50, glam_args)
                    _push_pull_cost_51 = glam_release!(_push_pull_cost_51, glam_args)
                    _push_pull_degree_sum_48 = glam_release!(_push_pull_degree_sum_48, glam_args)
                    if _push_pull_condition_52[]
                        _push_pull_condition_52 = glam_release!(_push_pull_condition_52, glam_args)
                        _active_result_40 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_L_11_T_46, 0), ))
                        _short_circuit_379 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_40, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_42e9c8b119f248e6b37d58b8723a082d(_active_26, __G_L_11_T_46, __D_frontier_7_prev_25, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _active_result_40, _short_circuit_379, finch_size(_active_26, 0), finch_size(__G_L_11_T_46, 0))
                        _active_26 = glam_release!(_active_26, glam_args)
                        _short_circuit_379 = glam_release!(_short_circuit_379, glam_args)
                    else
                        _push_pull_condition_52 = glam_release!(_push_pull_condition_52, glam_args)
                        _active_result_40 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_11, 1), ))
                        (__D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_40, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_fcd9c992f00242e297a777f6e4944dac(_active_26, _G_L_11, __D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _active_result_40, finch_size(_active_26, 0), finch_size(_G_L_11, 1))
                        _active_26 = glam_release!(_active_26, glam_args)
                    end
                    __active_result_40_stored_54 = glam_stored(_active_result_40)
                    __D_frontier_7_stored_55 = glam_stored(_D_frontier_7)
                    _push_pull_degree_sum_56 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_58 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_59 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_60 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_40, _bucket_4, _delta_2, _hi_10, _lo_9, _push_pull_condition_60, _start_3, D, ) = kernel_bdb4e7345d43457cbc24649020cffedd(_D_frontier_7, __G_L_11_degree_49, __active_result_40_stored_54, __G_L_11_T_46, __D_frontier_7_stored_55, _G_L_11, __D_frontier_7_prev_25, _D_reached_8, _G_H_14, _active_result_40, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _push_pull_degree_sum_56, _push_pull_cost_58, _push_pull_cost_59, _push_pull_condition_60, finch_size(_D_frontier_7, 0))
                    __D_frontier_7_stored_55 = glam_release!(__D_frontier_7_stored_55, glam_args)
                    __active_result_40_stored_54 = glam_release!(__active_result_40_stored_54, glam_args)
                    _push_pull_cost_58 = glam_release!(_push_pull_cost_58, glam_args)
                    _push_pull_cost_59 = glam_release!(_push_pull_cost_59, glam_args)
                    _push_pull_degree_sum_56 = glam_release!(_push_pull_degree_sum_56, glam_args)
                    if _push_pull_condition_60[]
                        _push_pull_condition_60 = glam_release!(_push_pull_condition_60, glam_args)
                        __D_reached_8_new_38 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_40, 0), ))
                        _short_circuit_525 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_7_prev_25, __D_reached_8_new_38, __G_L_11_T_46, __G_L_11_degree_49, _D_reached_8, _G_H_14, _G_L_11, _active_result_40, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_727597ea740641c0828499c8f5546194(_active_result_40, _D_frontier_7, __G_L_11_T_46, __D_frontier_7_prev_25, __G_L_11_degree_49, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, __D_reached_8_new_38, _short_circuit_525, finch_size(_active_result_40, 0), finch_size(_D_frontier_7, 0))
                        _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                        _short_circuit_525 = glam_release!(_short_circuit_525, glam_args)
                    else
                        _push_pull_condition_60 = glam_release!(_push_pull_condition_60, glam_args)
                        __D_reached_8_new_38 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_40, 0), ))
                        (__D_frontier_7_prev_25, __D_reached_8_new_38, __G_L_11_T_46, __G_L_11_degree_49, _D_reached_8, _G_H_14, _G_L_11, _active_result_40, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_dcb6ea4b277f410ebc5774827f846330(_active_result_40, _D_frontier_7, _G_L_11, __D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_reached_8, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, __D_reached_8_new_38, finch_size(_active_result_40, 0), finch_size(_D_frontier_7, 0))
                        _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                    end
                    __D_reached_8_merged_39 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_40, 0), ))
                    _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_40, 0), ))
                    _count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_17 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_8, glam_args)
                    (__D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_17, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_76722facb09e4d289958236ce74371ac(_active_result_40, __D_reached_8_new_38, _D_reached_8, _lo_9, _hi_10, D, __D_frontier_7_prev_25, __G_L_11_T_46, __G_L_11_degree_49, _G_H_14, _G_L_11, _bucket_4, _delta_2, _start_3, __D_reached_8_merged_39, _D_frontier_7, _count_6, _condition_17, finch_size(_active_result_40, 0), finch_size(__D_reached_8_merged_39, 0), finch_size(_D_frontier_7, 0))
                    __D_reached_8_new_38 = glam_release!(__D_reached_8_new_38, glam_args)
                    _active_result_40 = glam_release!(_active_result_40, glam_args)
                    _count_6 = glam_release!(_count_6, glam_args)
                end
                _condition_17 = glam_release!(_condition_17, glam_args)
                break
            end
            _condition_17 = glam_release!(_condition_17, glam_args)
            _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _D_reached_8 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            _remaining_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_frontier_7_prev_27, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_22, _delta_2, _start_3, D, ) = kernel_1770ebf0e3e3487382cd07a34a4ebbd0(D, _lo_9, _hi_10, _G_H_14, _bucket_4, _start_3, _delta_2, _G_L_11, _D_frontier_7, _D_reached_8, _remaining_5, _condition_22, finch_size(D, 0), finch_size(_G_H_14, 1), finch_size(_D_frontier_7, 0), finch_size(_D_reached_8, 0))
            _hi_10 = glam_release!(_hi_10, glam_args)
            _lo_9 = glam_release!(_lo_9, glam_args)
            _remaining_5 = glam_release!(_remaining_5, glam_args)
            __G_L_11_T_61 = glam_transpose(_G_L_11)
            __G_L_11_degree_64 = glam_out_degree(_G_L_11)
            __G_H_14_T_83 = glam_transpose(_G_H_14)
            __G_H_14_degree_86 = glam_out_degree(_G_H_14)
            while _condition_22[]
                _condition_22 = glam_release!(_condition_22, glam_args)
                _lo_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_10 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_17 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_17, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_b21af21e9d5f43c4a3998b94b9d382c9(_start_3, _bucket_4, _delta_2, D, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _lo_9, _hi_10, _D_frontier_7, _count_6, _condition_17, finch_size(D, 0), finch_size(_D_frontier_7, 0))
                _count_6 = glam_release!(_count_6, glam_args)
                while _condition_17[]
                    _condition_17 = glam_release!(_condition_17, glam_args)
                    __D_frontier_7_prev_25 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_7, 0), ))
                    (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_a592186b7200400681eeaadcbd182e48(_D_frontier_7, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, __D_frontier_7_prev_25, finch_size(_D_frontier_7, 0))
                    _D_reached_8 = glam_release!(_D_reached_8, glam_args)
                    __D_frontier_7_stored_62 = glam_stored(_D_frontier_7)
                    _push_pull_degree_sum_63 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_65 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_66 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_67 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _push_pull_condition_67, _start_3, D, ) = kernel_2d204a9b099f467a856a82ba635c8523(_D_frontier_7, __G_L_11_degree_64, __G_L_11_T_61, __D_frontier_7_stored_62, _G_L_11, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _push_pull_degree_sum_63, _push_pull_cost_65, _push_pull_cost_66, _push_pull_condition_67, finch_size(_D_frontier_7, 0))
                    __D_frontier_7_stored_62 = glam_release!(__D_frontier_7_stored_62, glam_args)
                    _push_pull_cost_65 = glam_release!(_push_pull_cost_65, glam_args)
                    _push_pull_cost_66 = glam_release!(_push_pull_cost_66, glam_args)
                    _push_pull_degree_sum_63 = glam_release!(_push_pull_degree_sum_63, glam_args)
                    if _push_pull_condition_67[]
                        _push_pull_condition_67 = glam_release!(_push_pull_condition_67, glam_args)
                        _D_reached_8 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_L_11_T_61, 0), ))
                        _short_circuit_872 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_3c6ee9be0d4643298ed0135999eb9fcc(_D_frontier_7, __G_L_11_T_61, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_degree_64, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _D_reached_8, _short_circuit_872, finch_size(_D_frontier_7, 0), finch_size(__G_L_11_T_61, 0))
                        _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                        _short_circuit_872 = glam_release!(_short_circuit_872, glam_args)
                    else
                        _push_pull_condition_67 = glam_release!(_push_pull_condition_67, glam_args)
                        _D_reached_8 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_11, 1), ))
                        (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_d0de025c45cb4af8a897cb4e828c20dc(_D_frontier_7, _G_L_11, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _D_reached_8, finch_size(_D_frontier_7, 0), finch_size(_G_L_11, 1))
                        _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                    end
                    _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_reached_8, 0), ))
                    _count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_17 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_17, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_d6c4ded182614bc6ac8e3e363a56dc90(_D_reached_8, _lo_9, _hi_10, D, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _G_H_14, _G_L_11, _bucket_4, _delta_2, _start_3, _D_frontier_7, _count_6, _condition_17, finch_size(_D_reached_8, 0), finch_size(_D_frontier_7, 0))
                    _count_6 = glam_release!(_count_6, glam_args)
                    while _condition_17[]
                        _condition_17 = glam_release!(_condition_17, glam_args)
                        _active_26 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_7_prev_25, 0), ))
                        (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_26, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_ab00a3daa1cc48a0a1f78d8e49dbfba8(__D_frontier_7_prev_25, _D_frontier_7, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _active_26, finch_size(__D_frontier_7_prev_25, 0), finch_size(_active_26, 0))
                        __active_26_stored_69 = glam_stored(_active_26)
                        _push_pull_degree_sum_70 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_72 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_73 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_74 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_26, _bucket_4, _delta_2, _hi_10, _lo_9, _push_pull_condition_74, _start_3, D, ) = kernel_e07a7168beb44de3a534ecfd9b5d4256(_active_26, __G_L_11_degree_64, __G_L_11_T_61, __active_26_stored_69, _G_L_11, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, _D_frontier_7, _D_reached_8, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _push_pull_degree_sum_70, _push_pull_cost_72, _push_pull_cost_73, _push_pull_condition_74, finch_size(_active_26, 0))
                        __active_26_stored_69 = glam_release!(__active_26_stored_69, glam_args)
                        _push_pull_cost_72 = glam_release!(_push_pull_cost_72, glam_args)
                        _push_pull_cost_73 = glam_release!(_push_pull_cost_73, glam_args)
                        _push_pull_degree_sum_70 = glam_release!(_push_pull_degree_sum_70, glam_args)
                        if _push_pull_condition_74[]
                            _push_pull_condition_74 = glam_release!(_push_pull_condition_74, glam_args)
                            _active_result_33 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_L_11_T_61, 0), ))
                            _short_circuit_1140 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_33, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_daff95846b764651808ea6393c711f4d(_active_26, __G_L_11_T_61, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _active_result_33, _short_circuit_1140, finch_size(_active_26, 0), finch_size(__G_L_11_T_61, 0))
                            _active_26 = glam_release!(_active_26, glam_args)
                            _short_circuit_1140 = glam_release!(_short_circuit_1140, glam_args)
                        else
                            _push_pull_condition_74 = glam_release!(_push_pull_condition_74, glam_args)
                            _active_result_33 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_11, 1), ))
                            (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_33, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_c6933101c94c4c24a41724204fc42913(_active_26, _G_L_11, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _active_result_33, finch_size(_active_26, 0), finch_size(_G_L_11, 1))
                            _active_26 = glam_release!(_active_26, glam_args)
                        end
                        __active_result_33_stored_76 = glam_stored(_active_result_33)
                        __D_frontier_7_stored_77 = glam_stored(_D_frontier_7)
                        _push_pull_degree_sum_78 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_80 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_81 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_82 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_33, _bucket_4, _delta_2, _hi_10, _lo_9, _push_pull_condition_82, _start_3, D, ) = kernel_11e7e3cfe7b44f7ebbbb2596ef46dffa(_D_frontier_7, __G_L_11_degree_64, __active_result_33_stored_76, __G_L_11_T_61, __D_frontier_7_stored_77, _G_L_11, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, _D_reached_8, _G_H_14, _active_result_33, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, _push_pull_degree_sum_78, _push_pull_cost_80, _push_pull_cost_81, _push_pull_condition_82, finch_size(_D_frontier_7, 0))
                        __D_frontier_7_stored_77 = glam_release!(__D_frontier_7_stored_77, glam_args)
                        __active_result_33_stored_76 = glam_release!(__active_result_33_stored_76, glam_args)
                        _push_pull_cost_80 = glam_release!(_push_pull_cost_80, glam_args)
                        _push_pull_cost_81 = glam_release!(_push_pull_cost_81, glam_args)
                        _push_pull_degree_sum_78 = glam_release!(_push_pull_degree_sum_78, glam_args)
                        if _push_pull_condition_82[]
                            _push_pull_condition_82 = glam_release!(_push_pull_condition_82, glam_args)
                            __D_reached_8_new_31 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_33, 0), ))
                            _short_circuit_1316 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __D_reached_8_new_31, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _active_result_33, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_9e9da4da43344dc494433303fbc41d39(_active_result_33, _D_frontier_7, __G_L_11_T_61, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, __D_reached_8_new_31, _short_circuit_1316, finch_size(_active_result_33, 0), finch_size(_D_frontier_7, 0))
                            _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                            _short_circuit_1316 = glam_release!(_short_circuit_1316, glam_args)
                        else
                            _push_pull_condition_82 = glam_release!(_push_pull_condition_82, glam_args)
                            __D_reached_8_new_31 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_33, 0), ))
                            (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __D_reached_8_new_31, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _active_result_33, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_8d5a5740a9364002b86c0913b3e2ea15(_active_result_33, _D_frontier_7, _G_L_11, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _bucket_4, _delta_2, _hi_10, _lo_9, _start_3, D, __D_reached_8_new_31, finch_size(_active_result_33, 0), finch_size(_D_frontier_7, 0))
                            _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                        end
                        __D_reached_8_merged_32 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_33, 0), ))
                        _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_33, 0), ))
                        _count_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_17 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_8, glam_args)
                        (__D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_17, _delta_2, _hi_10, _lo_9, _start_3, D, ) = kernel_8e0490c0622448e08663b73fd0db19eb(_active_result_33, __D_reached_8_new_31, _D_reached_8, _lo_9, _hi_10, D, __D_frontier_7_prev_25, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _G_H_14, _G_L_11, _bucket_4, _delta_2, _start_3, __D_reached_8_merged_32, _D_frontier_7, _count_6, _condition_17, finch_size(_active_result_33, 0), finch_size(__D_reached_8_merged_32, 0), finch_size(_D_frontier_7, 0))
                        __D_reached_8_new_31 = glam_release!(__D_reached_8_new_31, glam_args)
                        _active_result_33 = glam_release!(_active_result_33, glam_args)
                        _count_6 = glam_release!(_count_6, glam_args)
                    end
                    _condition_17 = glam_release!(_condition_17, glam_args)
                    break
                end
                _condition_17 = glam_release!(_condition_17, glam_args)
                _D_frontier_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _active_28 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_28, _bucket_4, _delta_2, _start_3, D, ) = kernel_701a7bc9311245f6b2fdf2981839331f(D, _lo_9, _hi_10, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _start_3, _D_frontier_7, _active_28, finch_size(D, 0), finch_size(__D_frontier_7_prev_27, 0), finch_size(_active_28, 0))
                _hi_10 = glam_release!(_hi_10, glam_args)
                _lo_9 = glam_release!(_lo_9, glam_args)
                __active_28_stored_84 = glam_stored(_active_28)
                _push_pull_degree_sum_85 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_87 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_88 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_89 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_28, _bucket_4, _delta_2, _push_pull_condition_89, _start_3, D, ) = kernel_117f01d04cc14fb5be10d0f63db155c3(_active_28, __G_H_14_degree_86, __G_H_14_T_83, __active_28_stored_84, _G_H_14, __D_frontier_7_prev_27, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_L_11, _bucket_4, _delta_2, _start_3, D, _push_pull_degree_sum_85, _push_pull_cost_87, _push_pull_cost_88, _push_pull_condition_89, finch_size(_active_28, 0))
                __active_28_stored_84 = glam_release!(__active_28_stored_84, glam_args)
                _push_pull_cost_87 = glam_release!(_push_pull_cost_87, glam_args)
                _push_pull_cost_88 = glam_release!(_push_pull_cost_88, glam_args)
                _push_pull_degree_sum_85 = glam_release!(_push_pull_degree_sum_85, glam_args)
                if _push_pull_condition_89[]
                    _push_pull_condition_89 = glam_release!(_push_pull_condition_89, glam_args)
                    _active_result_37 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__G_H_14_T_83, 0), ))
                    _short_circuit_1547 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_37, _bucket_4, _delta_2, _start_3, D, ) = kernel_c14b32208b8546179eb0c8ccd89ef832(_active_28, __G_H_14_T_83, __D_frontier_7_prev_27, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _start_3, D, _active_result_37, _short_circuit_1547, finch_size(_active_28, 0), finch_size(__G_H_14_T_83, 0))
                    _active_28 = glam_release!(_active_28, glam_args)
                    _short_circuit_1547 = glam_release!(_short_circuit_1547, glam_args)
                else
                    _push_pull_condition_89 = glam_release!(_push_pull_condition_89, glam_args)
                    _active_result_37 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_H_14, 1), ))
                    (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_37, _bucket_4, _delta_2, _start_3, D, ) = kernel_df0284166d474b5c83fb4cfb00395e82(_active_28, _G_H_14, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_L_11, _bucket_4, _delta_2, _start_3, D, _active_result_37, finch_size(_active_28, 0), finch_size(_G_H_14, 1))
                    _active_28 = glam_release!(_active_28, glam_args)
                end
                __active_result_37_stored_91 = glam_stored(_active_result_37)
                __D_frontier_7_stored_92 = glam_stored(_D_frontier_7)
                _push_pull_degree_sum_93 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_95 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_96 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_97 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_frontier_7, _D_reached_8, _G_H_14, _G_L_11, _active_result_37, _bucket_4, _delta_2, _push_pull_condition_97, _start_3, D, ) = kernel_73e7e7f246434955a31c029c10d880f8(_D_frontier_7, __G_H_14_degree_86, __active_result_37_stored_91, __G_H_14_T_83, __D_frontier_7_stored_92, _G_H_14, __D_frontier_7_prev_27, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_L_11, _active_result_37, _bucket_4, _delta_2, _start_3, D, _push_pull_degree_sum_93, _push_pull_cost_95, _push_pull_cost_96, _push_pull_condition_97, finch_size(_D_frontier_7, 0))
                __D_frontier_7_stored_92 = glam_release!(__D_frontier_7_stored_92, glam_args)
                __active_result_37_stored_91 = glam_release!(__active_result_37_stored_91, glam_args)
                _push_pull_cost_95 = glam_release!(_push_pull_cost_95, glam_args)
                _push_pull_cost_96 = glam_release!(_push_pull_cost_96, glam_args)
                _push_pull_degree_sum_93 = glam_release!(_push_pull_degree_sum_93, glam_args)
                if _push_pull_condition_97[]
                    _push_pull_condition_97 = glam_release!(_push_pull_condition_97, glam_args)
                    __D_reached_8_new_35 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_37, 0), ))
                    _short_circuit_1702 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_frontier_7_prev_27, __D_reached_8_new_35, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _active_result_37, _bucket_4, _delta_2, _start_3, D, ) = kernel_77dc4a19efa245f28e2c0fae97594bc7(_active_result_37, _D_frontier_7, __G_H_14_T_83, __D_frontier_7_prev_27, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _delta_2, _start_3, D, __D_reached_8_new_35, _short_circuit_1702, finch_size(_active_result_37, 0), finch_size(_D_frontier_7, 0))
                    _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                    _short_circuit_1702 = glam_release!(_short_circuit_1702, glam_args)
                else
                    _push_pull_condition_97 = glam_release!(_push_pull_condition_97, glam_args)
                    __D_reached_8_new_35 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_37, 0), ))
                    (__D_frontier_7_prev_27, __D_reached_8_new_35, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _active_result_37, _bucket_4, _delta_2, _start_3, D, ) = kernel_ce4e564d04a74e6888bb0c67f66d46b0(_active_result_37, _D_frontier_7, _G_H_14, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_L_11, _bucket_4, _delta_2, _start_3, D, __D_reached_8_new_35, finch_size(_active_result_37, 0), finch_size(_D_frontier_7, 0))
                    _D_frontier_7 = glam_release!(_D_frontier_7, glam_args)
                end
                __D_reached_8_merged_36 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_37, 0), ))
                _remaining_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(_D_reached_8, glam_args)
                (__D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _D_reached_8, _G_H_14, _G_L_11, _bucket_4, _condition_22, _delta_2, _start_3, D, ) = kernel_49fd1228318146a492a4276430f4762e(_active_result_37, __D_reached_8_new_35, _D_reached_8, D, _bucket_4, _start_3, _delta_2, __D_frontier_7_prev_27, __G_H_14_T_83, __G_H_14_degree_86, __G_L_11_T_61, __G_L_11_degree_64, _G_H_14, _G_L_11, __D_reached_8_merged_36, _remaining_5, _condition_22, finch_size(_active_result_37, 0), finch_size(D, 0), finch_size(__D_reached_8_merged_36, 0))
                __D_reached_8_new_35 = glam_release!(__D_reached_8_new_35, glam_args)
                _active_result_37 = glam_release!(_active_result_37, glam_args)
                _remaining_5 = glam_release!(_remaining_5, glam_args)
            end
            _condition_22 = glam_release!(_condition_22, glam_args)
            break
        end
        _condition_22 = glam_release!(_condition_22, glam_args)
        _G_H_14 = glam_release!(_G_H_14, glam_args)
        _G_L_11 = glam_release!(_G_L_11, glam_args)
        _bucket_4 = glam_release!(_bucket_4, glam_args)
        _delta_2 = glam_release!(_delta_2, glam_args)
        _start_3 = glam_release!(_start_3, glam_args)
    else
        _condition_24 = glam_release!(_condition_24, glam_args)
        _init_arg_110 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_110, D, G, ) = kernel_80c8450c14a048719bf9d99ae1bd51b1(D, G, _init_arg_110)
        _init_arg_110 = glam_release!(_init_arg_110, glam_args)
        _changed_108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_108, D, G, ) = kernel_02779243f3c941fc946bf5137944ecf2(D, G, _changed_108)
        while _changed_108[]
            _changed_108 = glam_release!(_changed_108, glam_args)
            _D_prev_29 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
            (_D_prev_29, D, D_new, G, ) = kernel_5f58dfb0fe8e4a969a399009c6918627(D, G, _D_prev_29, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _G_T_98 = glam_transpose(G)
            _G_degree_101 = glam_out_degree(G)
            _init_arg_107 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_29, _G_T_98, _G_degree_101, _init_arg_107, D, D_new, G, ) = kernel_e57eda0b65fa4ea994c9326b2b3dbe62(D, _D_prev_29, _G_T_98, _G_degree_101, D_new, G, _init_arg_107)
            _init_arg_107 = glam_release!(_init_arg_107, glam_args)
            _changed_105 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_29, _G_T_98, _G_degree_101, _changed_105, D, D_new, G, ) = kernel_c599c651e2964f9bb3de22daed4ef7ce(_D_prev_29, _G_T_98, _G_degree_101, D, D_new, G, _changed_105)
            while _changed_105[]
                _changed_105 = glam_release!(_changed_105, glam_args)
                _D_prev_106 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _active_30 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                (_D_prev_106, _D_prev_29, _G_T_98, _G_degree_101, _active_30, D, D_new, G, ) = kernel_f3e94d3bd31f4661beb5cf12dd05052e(D, _D_prev_29, _G_T_98, _G_degree_101, D_new, G, _D_prev_106, _active_30, finch_size(D, 0), finch_size(_D_prev_29, 0), finch_size(_active_30, 0))
                __active_30_stored_99 = glam_stored(_active_30)
                _push_pull_degree_sum_100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_102 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_103 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_106, _D_prev_29, _G_T_98, _G_degree_101, _active_30, _push_pull_condition_104, D, D_new, G, ) = kernel_799ab29284254fd39801b3a0722e8a58(_active_30, D, _G_degree_101, _G_T_98, __active_30_stored_99, G, _D_prev_106, _D_prev_29, D_new, _push_pull_degree_sum_100, _push_pull_cost_102, _push_pull_cost_103, _push_pull_condition_104, finch_size(_active_30, 0))
                __active_30_stored_99 = glam_release!(__active_30_stored_99, glam_args)
                _push_pull_cost_102 = glam_release!(_push_pull_cost_102, glam_args)
                _push_pull_cost_103 = glam_release!(_push_pull_cost_103, glam_args)
                _push_pull_degree_sum_100 = glam_release!(_push_pull_degree_sum_100, glam_args)
                if _push_pull_condition_104[]
                    _push_pull_condition_104 = glam_release!(_push_pull_condition_104, glam_args)
                    _D_new_new_43 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_T_98, 0), ))
                    _short_circuit_1990 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_new_new_43, _D_prev_106, _D_prev_29, _G_T_98, _G_degree_101, D, D_new, G, ) = kernel_1349566ddaba4b61b07da992b4877383(_active_30, D, _G_T_98, _D_prev_106, _D_prev_29, _G_degree_101, D_new, G, _D_new_new_43, _short_circuit_1990, finch_size(_active_30, 0), finch_size(_G_T_98, 0))
                    _active_30 = glam_release!(_active_30, glam_args)
                    _short_circuit_1990 = glam_release!(_short_circuit_1990, glam_args)
                else
                    _push_pull_condition_104 = glam_release!(_push_pull_condition_104, glam_args)
                    _D_new_new_43 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                    (_D_new_new_43, _D_prev_106, _D_prev_29, _G_T_98, _G_degree_101, D, D_new, G, ) = kernel_299a75ef4264454ea899284632640491(_active_30, D, G, _D_prev_106, _D_prev_29, _G_T_98, _G_degree_101, D_new, _D_new_new_43, finch_size(_active_30, 0), finch_size(G, 1))
                    _active_30 = glam_release!(_active_30, glam_args)
                end
                _D_new_merged_44 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D_new, 0), ))
                _changed_105 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_29, _G_T_98, _G_degree_101, _changed_105, D, D_new, G, ) = kernel_1a6e59a0776c4684a7925499c8c92954(D_new, _D_new_new_43, D, _D_prev_106, _D_prev_29, _G_T_98, _G_degree_101, G, _D_new_merged_44, _changed_105, finch_size(D_new, 0), finch_size(D, 0), finch_size(_D_new_merged_44, 0))
                _D_new_new_43 = glam_release!(_D_new_new_43, glam_args)
                _D_prev_106 = glam_release!(_D_prev_106, glam_args)
            end
            _changed_105 = glam_release!(_changed_105, glam_args)
            break
        end
        _changed_108 = glam_release!(_changed_108, glam_args)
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
