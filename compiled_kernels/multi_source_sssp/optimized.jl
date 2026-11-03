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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#2116 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2117 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2117, D, G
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
    Finch.@finch_kernel function kernel_0d43ca3e8a104e5ca37ea21e85519d31(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#2109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2110 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2096 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2105, #G_L#2102, #bucket#2095, #condition#2115, #delta#2093, #start#2094, D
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
    Finch.@finch_kernel function kernel_ec9b958231594812af86a574f77e764f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #count#2097 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2098, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2108, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_481ade3af54844f887e438cf987fc152(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                if !isequal(ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf),Inf)
                    v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
                end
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

# block kernel 3
# arguments: #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2097 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2108, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_2e7dfef7cef04e5196c938e41b9f2bd5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v21,v22,v23,v24)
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
        v0 .= Inf
        for v28 = 1:v23
            for v29 = 1:v24
                if !isequal(ifelse(Finch.and(Finch.and((v10[v29,v28] >= v2[]),(v10[v29,v28] < v3[])),!isequal(min(v10[v29,v28],v4[v29,v28]),v4[v29,v28])),v10[v29,v28],Inf),Inf)
                    v0[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v29,v28] >= v2[]),(v10[v29,v28] < v3[])),!isequal(min(v10[v29,v28],v4[v29,v28]),v4[v29,v28])),v10[v29,v28],Inf)
                end
            end
        end
        for v30 = 1:v23
            for v31 = 1:v24
                v4[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v11 .= 0
        for v32 = 1:v13
            for v33 = 1:v14
                v11[] += !isequal(v0[v33,v32],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 4
# arguments: ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2144 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2145 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2147 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, ##G_L#2102_T#2143, ##G_L#2102_stored#2144, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active#2119, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #push_pull_condition#2147, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_2b12f7247f5848ab987c8adf2c331a63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v31,v32)
        v13 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                if !isequal(ifelse(!isequal(v0[v34,v33],v1[v34,v33]),0,Inf),Inf)
                    v13[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v34,v33],v1[v34,v33]),0,Inf)
                end
            end
        end
        for v35 = 1:v31
            for v36 = 1:v32
                if !isequal(v13[Finch.follow(v36),v35],Inf)
                    v0[v36,v35] := v1[v36,v35]
                end
            end
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= (finch_size(v13,0) * finch_size(v2,0))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((finch_size(v13,0) * min(finch_size(v13,1),finch_size(v3,0))) * (v4[] / max(min(finch_size(v13,1),finch_size(v3,0)),1)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v0,v2,v4,v1,v5,v6,v3,v13,v7,v8,v9,v10,v16,v11,v12
    end
end)

# block kernel 5
# arguments: #active#2119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2144 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2134 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2422 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2098_prev#2118, ##G_L#2102_T#2143, ##G_L#2102_stored#2144, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active_result#2134, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_7d563698f6fd42e592b2259e2939579d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= Inf
        for v34 = 1:v16
            for v35 = 1:v18
                v15 .= Inf
                for v36 = 1:v17
                    v15[] <<min>>= (v0[Finch.follow(v36),v34] + v1[v36,v35])
                end
                if !isequal(v15[],Inf)
                    v14[v35,v34] <<min>>= v15[]
                end
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 6
# arguments: #active#2119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2144 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2134 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2098_prev#2118, ##G_L#2102_T#2143, ##G_L#2102_stored#2144, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active_result#2134, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_7f2dd6445a3343d3a5d5e7dccbb81bfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v18
                        if !isequal((v0[v34,v33] + v1[v35,v34]),Inf)
                            v14[v35,v33] <<min>>= (v0[v34,v33] + v1[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 7
# arguments: #active_result#2134 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2143 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2144 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2099_new#2132 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2099_merged#2133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2097 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, ##G_L#2102_T#2143, ##G_L#2102_stored#2144, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2108, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_88d00036c31c4102861ab7b134dfcda9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v36,v37)
        v14 .= Inf
        for v38 = 1:v18
            for v39 = 1:v21
                if !isequal(v1[v39,v38],Inf)
                    for v40 = 1:v19
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v40),v38],Inf),0,Inf) + v1[v39,v38] + v2[v40,v39]),Inf)
                            v14[v40,v38] <<min>>= (ifelse(!isequal(v0[Finch.follow(v40),v38],Inf),0,Inf) + v1[v39,v38] + v2[v40,v39])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v41 = 1:v18
            for v42 = 1:v19
                if !isequal(ifelse(!isequal(v0[v42,v41],Inf),v14[v42,v41],v3[v42,v41]),Inf)
                    v15[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v42,v41],Inf),v14[v42,v41],v3[v42,v41])
                end
            end
        end
        v1 .= Inf
        for v43 = 1:v36
            for v44 = 1:v37
                if !isequal(ifelse(Finch.and(Finch.and((v15[v44,v43] >= v4[]),(v15[v44,v43] < v5[])),!isequal(min(v15[v44,v43],v6[v44,v43]),v6[v44,v43])),v15[v44,v43],Inf),Inf)
                    v1[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v15[v44,v43] >= v4[]),(v15[v44,v43] < v5[])),!isequal(min(v15[v44,v43],v6[v44,v43]),v6[v44,v43])),v15[v44,v43],Inf)
                end
            end
        end
        for v45 = 1:v36
            for v46 = 1:v37
                v6[v46,v45] <<min>>= v15[v46,v45]
            end
        end
        v16 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                v16[] += !isequal(v1[v48,v47],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v7,v8,v9,v1,v15,v10,v2,v11,v17,v12,v5,v4,v13,v6
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#2096 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2120, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2115, #delta#2093, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_1196f294232c4e43ade5b9f0dde9bdf6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf),Inf)
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
                end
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
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 9
# arguments: #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #count#2097 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2108, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_84fb29dd3eb44721b54157a0b06c785b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v31,v32)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                if !isequal(ifelse(Finch.and((v3[v34,v33] >= v12[]),(v3[v34,v33] < v13[])),v3[v34,v33],Inf),Inf)
                    v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v34,v33] >= v12[]),(v3[v34,v33] < v13[])),v3[v34,v33],Inf)
                end
            end
        end
        v15 .= 0
        for v35 = 1:v31
            for v36 = 1:v32
                v15[] += !isequal(v14[v36,v35],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v7,v8,v14,v9,v10,v11,v1,v16,v2,v13,v12,v0,v3
    end
end)

# block kernel 10
# arguments: #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #G_H#2105, #G_L#2102, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9d82d6074e924b728c03264161555a81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(v0[v32,v31],Inf)
                    v14[v32,v31] <<Finch.initwrite(Inf)>>= v0[v32,v31]
                end
            end
        end
        return v14,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 11
# arguments: #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_stored#2149 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2151 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2153 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #G_H#2105, #G_L#2102, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #push_pull_condition#2153, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ac5209db91b7445db8aad248d8ba83cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= (finch_size(v0,0) * finch_size(v1,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((finch_size(v0,0) * min((v2[] / max(finch_size(v0,0),1)),finch_size(v3,0))) * (v4[] / max(min((v2[] / max(finch_size(v0,0),1)),finch_size(v3,0)),1)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v5,v6,v7,v8,v1,v4,v0,v9,v3,v10,v11,v12,v13,v18,v14,v15
    end
end)

# block kernel 12
# arguments: #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#2812 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{Inf, Float64}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_0ac040ee5577482c99e323361fe0e505(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        for v35 = 1:v17
            for v36 = 1:v19
                v16 .= Inf
                for v37 = 1:v18
                    v16[] <<min>>= (v0[v37,v35] + v1[v37,v36])
                end
                if !isequal(v16[],Inf)
                    v15[v36,v35] <<min>>= v16[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v19 = 1
    Finch.@finch_kernel function kernel_c9ad4291e9434fe494e42a2e11daddcb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    for v36 = 1:v19
                        if !isequal((v0[v35,v34] + v1[v36,v35]),Inf)
                            v15[v36,v34] <<min>>= (v0[v35,v34] + v1[v36,v35])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v15,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #count#2097 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2108, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_1b34b5eb4299462ba2a2adee207332c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                if !isequal(ifelse(Finch.and(Finch.and((v0[v37,v36] >= v1[]),(v0[v37,v36] < v2[])),!isequal(min(v0[v37,v36],v3[v37,v36]),v3[v37,v36])),v0[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v37,v36] >= v1[]),(v0[v37,v36] < v2[])),!isequal(min(v0[v37,v36],v3[v37,v36]),v3[v37,v36])),v0[v37,v36],Inf)
                end
            end
        end
        for v38 = 1:v18
            for v39 = 1:v19
                v3[v39,v38] <<min>>= v0[v39,v38]
            end
        end
        v16 .= 0
        for v40 = 1:v34
            for v41 = 1:v35
                v16[] += !isequal(v15[v41,v40],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v15,v0,v10,v11,v12,v17,v13,v2,v1,v14,v3
    end
end)

# block kernel 15
# arguments: ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2156 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2158 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active#2119, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #push_pull_condition#2158, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_1e039c96330042f4831c33d0456a50a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v38,v39)
        v16 .= Inf
        for v40 = 1:v20
            for v41 = 1:v21
                if !isequal(ifelse(!isequal(v0[v41,v40],v1[v41,v40]),0,Inf),Inf)
                    v16[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v41,v40],v1[v41,v40]),0,Inf)
                end
            end
        end
        for v42 = 1:v38
            for v43 = 1:v39
                if !isequal(v16[Finch.follow(v43),v42],Inf)
                    v0[v43,v42] := v1[v43,v42]
                end
            end
        end
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= (finch_size(v16,0) * finch_size(v2,0))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((finch_size(v16,0) * min(finch_size(v16,1),finch_size(v3,0))) * (v4[] / max(min(finch_size(v16,1),finch_size(v3,0)),1)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v0,v5,v6,v7,v2,v4,v1,v8,v9,v3,v16,v10,v11,v12,v13,v19,v14,v15
    end
end)

# block kernel 16
# arguments: #active#2119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2126 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3045 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active_result#2126, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a7261801f72747c190a8a856be4b438f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= Inf
        for v41 = 1:v19
            for v42 = 1:v21
                v18 .= Inf
                for v43 = 1:v20
                    v18[] <<min>>= (v0[Finch.follow(v43),v41] + v1[v43,v42])
                end
                if !isequal(v18[],Inf)
                    v17[v42,v41] <<min>>= v18[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 17
# arguments: #active#2119 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2126 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active_result#2126, #bucket#2095, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_f25bbb25410c4e57b31140cc7a92e46c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    for v42 = 1:v21
                        if !isequal((v0[v41,v40] + v1[v42,v41]),Inf)
                            v17[v42,v40] <<min>>= (v0[v41,v40] + v1[v42,v41])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v17,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 18
# arguments: #active_result#2126 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2099_new#2124 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2099_merged#2125 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2097 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2108 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2118, ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2108, #delta#2093, #hi#2101, #lo#2100, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v43 = 1
        v44 = 1
    Finch.@finch_kernel function kernel_0fe34899ce3d44ea9b49b82d26a898d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v43,v44)
        v17 .= Inf
        for v45 = 1:v21
            for v46 = 1:v24
                if !isequal(v1[v46,v45],Inf)
                    for v47 = 1:v22
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v47),v45],Inf),0,Inf) + v1[v46,v45] + v2[v47,v46]),Inf)
                            v17[v47,v45] <<min>>= (ifelse(!isequal(v0[Finch.follow(v47),v45],Inf),0,Inf) + v1[v46,v45] + v2[v47,v46])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v48 = 1:v21
            for v49 = 1:v22
                if !isequal(ifelse(!isequal(v0[v49,v48],Inf),v17[v49,v48],v3[v49,v48]),Inf)
                    v18[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v49,v48],Inf),v17[v49,v48],v3[v49,v48])
                end
            end
        end
        v1 .= Inf
        for v50 = 1:v43
            for v51 = 1:v44
                if !isequal(ifelse(Finch.and(Finch.and((v18[v51,v50] >= v4[]),(v18[v51,v50] < v5[])),!isequal(min(v18[v51,v50],v6[v51,v50]),v6[v51,v50])),v18[v51,v50],Inf),Inf)
                    v1[v51,v50] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v18[v51,v50] >= v4[]),(v18[v51,v50] < v5[])),!isequal(min(v18[v51,v50],v6[v51,v50]),v6[v51,v50])),v18[v51,v50],Inf)
                end
            end
        end
        for v52 = 1:v43
            for v53 = 1:v44
                v6[v53,v52] <<min>>= v18[v53,v52]
            end
        end
        v19 .= 0
        for v54 = 1:v23
            for v55 = 1:v24
                v19[] += !isequal(v1[v55,v54],Inf)
            end
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v7,v8,v9,v10,v11,v12,v1,v18,v13,v2,v14,v20,v15,v5,v4,v16,v6
    end
end)

# block kernel 19
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#2121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2161 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active#2121, #bucket#2095, #delta#2093, #push_pull_condition#2163, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_8f32e48638114bfea770b4f237257f35(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v35,v36)
        v14 .= Inf
        for v37 = 1:v19
            for v38 = 1:v20
                if !isequal(ifelse(Finch.and((v0[v38,v37] >= v1[]),(v0[v38,v37] < v2[])),v0[v38,v37],Inf),Inf)
                    v14[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v38,v37] >= v1[]),(v0[v38,v37] < v2[])),v0[v38,v37],Inf)
                end
            end
        end
        v15 .= Inf
        for v39 = 1:v21
            for v40 = 1:v22
                if !isequal(ifelse(!isequal(v3[v40,v39],v14[v40,v39]),0,Inf),Inf)
                    v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v40,v39],v14[v40,v39]),0,Inf)
                end
            end
        end
        for v41 = 1:v35
            for v42 = 1:v36
                if !isequal(v15[Finch.follow(v42),v41],Inf)
                    v3[v42,v41] := v14[v42,v41]
                end
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= (finch_size(v15,0) * finch_size(v4,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((finch_size(v15,0) * min(finch_size(v15,1),finch_size(v5,0))) * (v6[] / max(min(finch_size(v15,1),finch_size(v5,0)),1)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v3,v4,v6,v7,v8,v14,v9,v5,v10,v15,v11,v12,v18,v13,v0
    end
end)

# block kernel 20
# arguments: #active#2121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2131 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3247 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active_result#2131, #bucket#2095, #delta#2093, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_989b5abbf3954e6fa8242a96d2202aa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v14,v10,v11,v12,v13
    end
end)

# block kernel 21
# arguments: #active#2121 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#2131 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_frontier#2098, #D_reached#2099, #G_H#2105, #G_L#2102, #active_result#2131, #bucket#2095, #delta#2093, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_74d589c5c9b047789ec666c84f90b219(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v14,v10,v11,v12,v13
    end
end)

# block kernel 22
# arguments: #active_result#2131 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2098 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2105 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2099 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#2095 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2094 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2098_prev#2120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_T#2159 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2105_stored#2160 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2102_T#2148 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2102_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2102 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2099_new#2129 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2099_merged#2130 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#2096 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2098_prev#2120, ##G_H#2105_T#2159, ##G_H#2105_stored#2160, ##G_L#2102_T#2148, ##G_L#2102_stored#2150, #D_reached#2099, #G_H#2105, #G_L#2102, #bucket#2095, #condition#2115, #delta#2093, #start#2094, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_e65ebf2cc38842ac9c3aae91dd628eca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27,v38,v39)
        v14 .= Inf
        for v40 = 1:v18
            for v41 = 1:v21
                if !isequal(v1[v41,v40],Inf)
                    for v42 = 1:v19
                        if !isequal((ifelse(!isequal(v0[Finch.follow(v42),v40],Inf),0,Inf) + v1[v41,v40] + v2[v42,v41]),Inf)
                            v14[v42,v40] <<min>>= (ifelse(!isequal(v0[Finch.follow(v42),v40],Inf),0,Inf) + v1[v41,v40] + v2[v42,v41])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v43 = 1:v18
            for v44 = 1:v19
                if !isequal(ifelse(!isequal(v0[v44,v43],Inf),v14[v44,v43],v3[v44,v43]),Inf)
                    v15[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v44,v43],Inf),v14[v44,v43],v3[v44,v43])
                end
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
        return v8,v9,v10,v11,v12,v15,v2,v13,v5,v17,v7,v6,v4
    end
end)

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2170 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2171 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2170, #init_arg#2171, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_ee30af26ce0e4e76b88af720de5298a7(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 24
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2168 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2168, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_494400652988434a8c11ba9ab18935ef(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2166 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2167 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2122, #init_arg#2166, #init_arg#2167, D, D_new, G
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
    Finch.@finch_kernel function kernel_50801eabf0434da7bb3ed55d1b5b8f17(v0,v1,v2,v3,v4,v5,v6,v7,v9,v12,v13)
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

# block kernel 26
# arguments: #D_prev#2122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2164 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2122, #changed#2164, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e71ff34eeb84937af13c885c97ff6fe(v0,v1,v2,v3,v4)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v2,v3
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2122 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2165 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2139 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2140 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#2164 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2122, #changed#2164, D, D_new, G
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
    Finch.@finch_kernel function kernel_e898c3a79a914ca0a9065e44d9113ab2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v19,v20,v23,v24)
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
    local D, _ok_2116, _condition_2117, _total_2109, _count_2110, _delta_2093, _G_L_2102, _G_H_2105, _start_2094, _bucket_2095, _remaining_2096, _condition_2115, _lo_2100, _hi_2101, _D_frontier_2098, _count_2097, _condition_2108, __D_frontier_2098_prev_2118, _D_reached_2099, __G_L_2102_T_2143, __G_L_2102_stored_2144, _active_2119, _push_pull_cost_2145, _push_pull_cost_2146, _push_pull_condition_2147, _active_result_2134, _short_circuit_2422, __D_reached_2099_new_2132, __D_reached_2099_merged_2133, __D_frontier_2098_prev_2120, __G_L_2102_T_2148, __G_L_2102_stored_2150, __G_H_2105_T_2159, __G_H_2105_stored_2160, __D_frontier_2098_stored_2149, _push_pull_cost_2151, _push_pull_cost_2152, _push_pull_condition_2153, _short_circuit_2812, _push_pull_cost_2156, _push_pull_cost_2157, _push_pull_condition_2158, _active_result_2126, _short_circuit_3045, __D_reached_2099_new_2124, __D_reached_2099_merged_2125, _active_2121, _push_pull_cost_2161, _push_pull_cost_2162, _push_pull_condition_2163, _active_result_2131, _short_circuit_3247, __D_reached_2099_new_2129, __D_reached_2099_merged_2130, _init_arg_2170, _init_arg_2171, _changed_2168, _D_prev_2122, D_new, _init_arg_2166, _init_arg_2167, _changed_2164, _D_prev_2165, _active_2123, _D_new_new_2139, _D_new_merged_2140
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_2116 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2117 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2117, D, G, ) = kernel_0d43ca3e8a104e5ca37ea21e85519d31(S, G, D, _ok_2116, _condition_2117, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_2116 = glam_release!(_ok_2116, glam_args)
    if _condition_2117[]
        _condition_2117 = glam_release!(_condition_2117, glam_args)
        _total_2109 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2110 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_2093 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_L_2102 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        _G_H_2105 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        _start_2094 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
        _bucket_2095 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _remaining_2096 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _condition_2115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_G_H_2105, _G_L_2102, _bucket_2095, _condition_2115, _delta_2093, _start_2094, D, ) = kernel_ec9b958231594812af86a574f77e764f(G, D, _total_2109, _count_2110, _delta_2093, _G_L_2102, _G_H_2105, _start_2094, _bucket_2095, _remaining_2096, _condition_2115, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_2110 = glam_release!(_count_2110, glam_args)
        _remaining_2096 = glam_release!(_remaining_2096, glam_args)
        _total_2109 = glam_release!(_total_2109, glam_args)
        while _condition_2115[]
            _condition_2115 = glam_release!(_condition_2115, glam_args)
            _lo_2100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _hi_2101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _D_frontier_2098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), finch_size(D, 1), ))
            _count_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_frontier_2098, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2108, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_481ade3af54844f887e438cf987fc152(_start_2094, _bucket_2095, _delta_2093, D, _G_H_2105, _G_L_2102, _lo_2100, _hi_2101, _D_frontier_2098, _count_2097, _condition_2108, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1))
            _count_2097 = glam_release!(_count_2097, glam_args)
            while _condition_2108[]
                _condition_2108 = glam_release!(_condition_2108, glam_args)
                __D_frontier_2098_prev_2118 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), ))
                _D_reached_2099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), ))
                _count_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_frontier_2098_prev_2118, _D_frontier_2098 = _D_frontier_2098, __D_frontier_2098_prev_2118
                (__D_frontier_2098_prev_2118, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2108, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_2e7dfef7cef04e5196c938e41b9f2bd5(_D_frontier_2098, _G_L_2102, _lo_2100, _hi_2101, D, _G_H_2105, _bucket_2095, _delta_2093, _start_2094, __D_frontier_2098_prev_2118, _D_reached_2099, _count_2097, _condition_2108, finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), finch_size(_G_L_2102, 1), finch_size(__D_frontier_2098_prev_2118, 0), finch_size(__D_frontier_2098_prev_2118, 1), finch_size(_D_reached_2099, 0), finch_size(_D_reached_2099, 1))
                _count_2097 = glam_release!(_count_2097, glam_args)
                __G_L_2102_T_2143 = glam_transpose(_G_L_2102)
                __G_L_2102_stored_2144 = glam_stored(_G_L_2102)
                while _condition_2108[]
                    _condition_2108 = glam_release!(_condition_2108, glam_args)
                    _active_2119 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2098_prev_2118, 0), finch_size(__D_frontier_2098_prev_2118, 1), ))
                    _push_pull_cost_2145 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_2146 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2147 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2098_prev_2118, __G_L_2102_T_2143, __G_L_2102_stored_2144, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_2119, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _push_pull_condition_2147, _start_2094, D, ) = kernel_2b12f7247f5848ab987c8adf2c331a63(__D_frontier_2098_prev_2118, _D_frontier_2098, __G_L_2102_T_2143, _G_L_2102, __G_L_2102_stored_2144, _D_reached_2099, _G_H_2105, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _active_2119, _push_pull_cost_2145, _push_pull_cost_2146, _push_pull_condition_2147, finch_size(__D_frontier_2098_prev_2118, 0), finch_size(__D_frontier_2098_prev_2118, 1), finch_size(_active_2119, 0), finch_size(_active_2119, 1))
                    _push_pull_cost_2145 = glam_release!(_push_pull_cost_2145, glam_args)
                    _push_pull_cost_2146 = glam_release!(_push_pull_cost_2146, glam_args)
                    if _push_pull_condition_2147[]
                        _push_pull_condition_2147 = glam_release!(_push_pull_condition_2147, glam_args)
                        _active_result_2134 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2119, 0), finch_size(__G_L_2102_T_2143, 0), ))
                        _short_circuit_2422 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2098_prev_2118, __G_L_2102_T_2143, __G_L_2102_stored_2144, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_result_2134, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_7d563698f6fd42e592b2259e2939579d(_active_2119, __G_L_2102_T_2143, __D_frontier_2098_prev_2118, __G_L_2102_stored_2144, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _active_result_2134, _short_circuit_2422, finch_size(_active_2119, 0), finch_size(_active_2119, 1), finch_size(__G_L_2102_T_2143, 0))
                        _active_2119 = glam_release!(_active_2119, glam_args)
                        _short_circuit_2422 = glam_release!(_short_circuit_2422, glam_args)
                    else
                        _push_pull_condition_2147 = glam_release!(_push_pull_condition_2147, glam_args)
                        _active_result_2134 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2119, 0), finch_size(_G_L_2102, 1), ))
                        (__D_frontier_2098_prev_2118, __G_L_2102_T_2143, __G_L_2102_stored_2144, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_result_2134, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_7f2dd6445a3343d3a5d5e7dccbb81bfa(_active_2119, _G_L_2102, __D_frontier_2098_prev_2118, __G_L_2102_T_2143, __G_L_2102_stored_2144, _D_frontier_2098, _D_reached_2099, _G_H_2105, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _active_result_2134, finch_size(_active_2119, 0), finch_size(_active_2119, 1), finch_size(_G_L_2102, 1))
                        _active_2119 = glam_release!(_active_2119, glam_args)
                    end
                    __D_reached_2099_new_2132 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_2134, 0), finch_size(_active_result_2134, 1), ))
                    __D_reached_2099_merged_2133 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_2134, 0), finch_size(_active_result_2134, 1), ))
                    _count_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_2099, glam_args)
                    (__D_frontier_2098_prev_2118, __G_L_2102_T_2143, __G_L_2102_stored_2144, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2108, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_88d00036c31c4102861ab7b134dfcda9(_active_result_2134, _D_frontier_2098, _G_L_2102, _D_reached_2099, _lo_2100, _hi_2101, D, __D_frontier_2098_prev_2118, __G_L_2102_T_2143, __G_L_2102_stored_2144, _G_H_2105, _bucket_2095, _delta_2093, _start_2094, __D_reached_2099_new_2132, __D_reached_2099_merged_2133, _count_2097, _condition_2108, finch_size(_active_result_2134, 0), finch_size(_active_result_2134, 1), finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), finch_size(__D_reached_2099_merged_2133, 0), finch_size(__D_reached_2099_merged_2133, 1))
                    __D_reached_2099_new_2132 = glam_release!(__D_reached_2099_new_2132, glam_args)
                    _active_result_2134 = glam_release!(_active_result_2134, glam_args)
                    _count_2097 = glam_release!(_count_2097, glam_args)
                end
                _condition_2108 = glam_release!(_condition_2108, glam_args)
                break
            end
            _condition_2108 = glam_release!(_condition_2108, glam_args)
            _D_frontier_2098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), finch_size(D, 1), ))
            _D_reached_2099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
            _remaining_2096 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_frontier_2098_prev_2120, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2115, _delta_2093, _start_2094, D, ) = kernel_1196f294232c4e43ade5b9f0dde9bdf6(D, _lo_2100, _hi_2101, _G_H_2105, _bucket_2095, _start_2094, _delta_2093, _G_L_2102, _D_frontier_2098, _D_reached_2099, _remaining_2096, _condition_2115, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_2105, 1), finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), finch_size(_D_reached_2099, 0), finch_size(_D_reached_2099, 1))
            _hi_2101 = glam_release!(_hi_2101, glam_args)
            _lo_2100 = glam_release!(_lo_2100, glam_args)
            _remaining_2096 = glam_release!(_remaining_2096, glam_args)
            __G_L_2102_T_2148 = glam_transpose(_G_L_2102)
            __G_L_2102_stored_2150 = glam_stored(_G_L_2102)
            __G_H_2105_T_2159 = glam_transpose(_G_H_2105)
            __G_H_2105_stored_2160 = glam_stored(_G_H_2105)
            while _condition_2115[]
                _condition_2115 = glam_release!(_condition_2115, glam_args)
                _lo_2100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), finch_size(D, 1), ))
                _count_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2108, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_84fb29dd3eb44721b54157a0b06c785b(_start_2094, _bucket_2095, _delta_2093, D, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_reached_2099, _G_H_2105, _G_L_2102, _lo_2100, _hi_2101, _D_frontier_2098, _count_2097, _condition_2108, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1))
                _count_2097 = glam_release!(_count_2097, glam_args)
                while _condition_2108[]
                    _condition_2108 = glam_release!(_condition_2108, glam_args)
                    __D_frontier_2098_prev_2118 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), ))
                    (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_9d82d6074e924b728c03264161555a81(_D_frontier_2098, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, __D_frontier_2098_prev_2118, finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1))
                    _D_reached_2099 = glam_release!(_D_reached_2099, glam_args)
                    __D_frontier_2098_stored_2149 = glam_stored(_D_frontier_2098)
                    _push_pull_cost_2151 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_2152 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2153 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _push_pull_condition_2153, _start_2094, D, ) = kernel_ac5209db91b7445db8aad248d8ba83cb(_D_frontier_2098, __G_L_2102_T_2148, __D_frontier_2098_stored_2149, _G_L_2102, __G_L_2102_stored_2150, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, _G_H_2105, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _push_pull_cost_2151, _push_pull_cost_2152, _push_pull_condition_2153)
                    __D_frontier_2098_stored_2149 = glam_release!(__D_frontier_2098_stored_2149, glam_args)
                    _push_pull_cost_2151 = glam_release!(_push_pull_cost_2151, glam_args)
                    _push_pull_cost_2152 = glam_release!(_push_pull_cost_2152, glam_args)
                    if _push_pull_condition_2153[]
                        _push_pull_condition_2153 = glam_release!(_push_pull_condition_2153, glam_args)
                        _D_reached_2099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2098, 0), finch_size(__G_L_2102_T_2148, 0), ))
                        _short_circuit_2812 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_0ac040ee5577482c99e323361fe0e505(_D_frontier_2098, __G_L_2102_T_2148, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_stored_2150, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _D_reached_2099, _short_circuit_2812, finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), finch_size(__G_L_2102_T_2148, 0))
                        _D_frontier_2098 = glam_release!(_D_frontier_2098, glam_args)
                        _short_circuit_2812 = glam_release!(_short_circuit_2812, glam_args)
                    else
                        _push_pull_condition_2153 = glam_release!(_push_pull_condition_2153, glam_args)
                        _D_reached_2099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2098, 0), finch_size(_G_L_2102, 1), ))
                        (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_c9ad4291e9434fe494e42a2e11daddcb(_D_frontier_2098, _G_L_2102, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _G_H_2105, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _D_reached_2099, finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), finch_size(_G_L_2102, 1))
                        _D_frontier_2098 = glam_release!(_D_frontier_2098, glam_args)
                    end
                    _D_frontier_2098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_reached_2099, 0), finch_size(_D_reached_2099, 1), ))
                    _count_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2108, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_1b34b5eb4299462ba2a2adee207332c8(_D_reached_2099, _lo_2100, _hi_2101, D, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _start_2094, _D_frontier_2098, _count_2097, _condition_2108, finch_size(_D_reached_2099, 0), finch_size(_D_reached_2099, 1), finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1))
                    _count_2097 = glam_release!(_count_2097, glam_args)
                    while _condition_2108[]
                        _condition_2108 = glam_release!(_condition_2108, glam_args)
                        _active_2119 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2098_prev_2118, 0), finch_size(__D_frontier_2098_prev_2118, 1), ))
                        _push_pull_cost_2156 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_2157 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2158 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_2119, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _push_pull_condition_2158, _start_2094, D, ) = kernel_1e039c96330042f4831c33d0456a50a8(__D_frontier_2098_prev_2118, _D_frontier_2098, __G_L_2102_T_2148, _G_L_2102, __G_L_2102_stored_2150, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, _D_reached_2099, _G_H_2105, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _active_2119, _push_pull_cost_2156, _push_pull_cost_2157, _push_pull_condition_2158, finch_size(__D_frontier_2098_prev_2118, 0), finch_size(__D_frontier_2098_prev_2118, 1), finch_size(_active_2119, 0), finch_size(_active_2119, 1))
                        _push_pull_cost_2156 = glam_release!(_push_pull_cost_2156, glam_args)
                        _push_pull_cost_2157 = glam_release!(_push_pull_cost_2157, glam_args)
                        if _push_pull_condition_2158[]
                            _push_pull_condition_2158 = glam_release!(_push_pull_condition_2158, glam_args)
                            _active_result_2126 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2119, 0), finch_size(__G_L_2102_T_2148, 0), ))
                            _short_circuit_3045 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_result_2126, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_a7261801f72747c190a8a856be4b438f(_active_2119, __G_L_2102_T_2148, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _active_result_2126, _short_circuit_3045, finch_size(_active_2119, 0), finch_size(_active_2119, 1), finch_size(__G_L_2102_T_2148, 0))
                            _active_2119 = glam_release!(_active_2119, glam_args)
                            _short_circuit_3045 = glam_release!(_short_circuit_3045, glam_args)
                        else
                            _push_pull_condition_2158 = glam_release!(_push_pull_condition_2158, glam_args)
                            _active_result_2126 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2119, 0), finch_size(_G_L_2102, 1), ))
                            (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_result_2126, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_f25bbb25410c4e57b31140cc7a92e46c(_active_2119, _G_L_2102, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _bucket_2095, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, _active_result_2126, finch_size(_active_2119, 0), finch_size(_active_2119, 1), finch_size(_G_L_2102, 1))
                            _active_2119 = glam_release!(_active_2119, glam_args)
                        end
                        __D_reached_2099_new_2124 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_2126, 0), finch_size(_active_result_2126, 1), ))
                        __D_reached_2099_merged_2125 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_2126, 0), finch_size(_active_result_2126, 1), ))
                        _count_2097 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2108 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2099, glam_args)
                        (__D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2108, _delta_2093, _hi_2101, _lo_2100, _start_2094, D, ) = kernel_0fe34899ce3d44ea9b49b82d26a898d7(_active_result_2126, _D_frontier_2098, _G_L_2102, _D_reached_2099, _lo_2100, _hi_2101, D, __D_frontier_2098_prev_2118, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _G_H_2105, _bucket_2095, _delta_2093, _start_2094, __D_reached_2099_new_2124, __D_reached_2099_merged_2125, _count_2097, _condition_2108, finch_size(_active_result_2126, 0), finch_size(_active_result_2126, 1), finch_size(_D_frontier_2098, 0), finch_size(_D_frontier_2098, 1), finch_size(__D_reached_2099_merged_2125, 0), finch_size(__D_reached_2099_merged_2125, 1))
                        __D_reached_2099_new_2124 = glam_release!(__D_reached_2099_new_2124, glam_args)
                        _active_result_2126 = glam_release!(_active_result_2126, glam_args)
                        _count_2097 = glam_release!(_count_2097, glam_args)
                    end
                    _condition_2108 = glam_release!(_condition_2108, glam_args)
                    break
                end
                _condition_2108 = glam_release!(_condition_2108, glam_args)
                _D_frontier_2098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), finch_size(D, 1), ))
                _active_2121 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _push_pull_cost_2161 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _push_pull_cost_2162 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_2121, _bucket_2095, _delta_2093, _push_pull_condition_2163, _start_2094, D, ) = kernel_8f32e48638114bfea770b4f237257f35(D, _lo_2100, _hi_2101, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, _G_H_2105, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_reached_2099, _G_L_2102, _bucket_2095, _delta_2093, _start_2094, _D_frontier_2098, _active_2121, _push_pull_cost_2161, _push_pull_cost_2162, _push_pull_condition_2163, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_2098_prev_2120, 0), finch_size(__D_frontier_2098_prev_2120, 1), finch_size(_active_2121, 0), finch_size(_active_2121, 1))
                _hi_2101 = glam_release!(_hi_2101, glam_args)
                _lo_2100 = glam_release!(_lo_2100, glam_args)
                _push_pull_cost_2161 = glam_release!(_push_pull_cost_2161, glam_args)
                _push_pull_cost_2162 = glam_release!(_push_pull_cost_2162, glam_args)
                if _push_pull_condition_2163[]
                    _push_pull_condition_2163 = glam_release!(_push_pull_condition_2163, glam_args)
                    _active_result_2131 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2121, 0), finch_size(__G_H_2105_T_2159, 0), ))
                    _short_circuit_3247 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_result_2131, _bucket_2095, _delta_2093, _start_2094, D, ) = kernel_989b5abbf3954e6fa8242a96d2202aa6(_active_2121, __G_H_2105_T_2159, __D_frontier_2098_prev_2120, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _delta_2093, _start_2094, D, _active_result_2131, _short_circuit_3247, finch_size(_active_2121, 0), finch_size(_active_2121, 1), finch_size(__G_H_2105_T_2159, 0))
                    _active_2121 = glam_release!(_active_2121, glam_args)
                    _short_circuit_3247 = glam_release!(_short_circuit_3247, glam_args)
                else
                    _push_pull_condition_2163 = glam_release!(_push_pull_condition_2163, glam_args)
                    _active_result_2131 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_2121, 0), finch_size(_G_H_2105, 1), ))
                    (__D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_H_2105, _G_L_2102, _active_result_2131, _bucket_2095, _delta_2093, _start_2094, D, ) = kernel_74d589c5c9b047789ec666c84f90b219(_active_2121, _G_H_2105, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_frontier_2098, _D_reached_2099, _G_L_2102, _bucket_2095, _delta_2093, _start_2094, D, _active_result_2131, finch_size(_active_2121, 0), finch_size(_active_2121, 1), finch_size(_G_H_2105, 1))
                    _active_2121 = glam_release!(_active_2121, glam_args)
                end
                __D_reached_2099_new_2129 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_2131, 0), finch_size(_active_result_2131, 1), ))
                __D_reached_2099_merged_2130 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_2131, 0), finch_size(_active_result_2131, 1), ))
                _remaining_2096 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(_D_reached_2099, glam_args)
                (__D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _D_reached_2099, _G_H_2105, _G_L_2102, _bucket_2095, _condition_2115, _delta_2093, _start_2094, D, ) = kernel_e65ebf2cc38842ac9c3aae91dd628eca(_active_result_2131, _D_frontier_2098, _G_H_2105, _D_reached_2099, D, _bucket_2095, _start_2094, _delta_2093, __D_frontier_2098_prev_2120, __G_H_2105_T_2159, __G_H_2105_stored_2160, __G_L_2102_T_2148, __G_L_2102_stored_2150, _G_L_2102, __D_reached_2099_new_2129, __D_reached_2099_merged_2130, _remaining_2096, _condition_2115, finch_size(_active_result_2131, 0), finch_size(_active_result_2131, 1), finch_size(_D_frontier_2098, 1), finch_size(D, 0), finch_size(D, 1), finch_size(__D_reached_2099_merged_2130, 0), finch_size(__D_reached_2099_merged_2130, 1))
                __D_reached_2099_new_2129 = glam_release!(__D_reached_2099_new_2129, glam_args)
                _D_frontier_2098 = glam_release!(_D_frontier_2098, glam_args)
                _active_result_2131 = glam_release!(_active_result_2131, glam_args)
                _remaining_2096 = glam_release!(_remaining_2096, glam_args)
            end
            _condition_2115 = glam_release!(_condition_2115, glam_args)
            break
        end
        _condition_2115 = glam_release!(_condition_2115, glam_args)
        _G_H_2105 = glam_release!(_G_H_2105, glam_args)
        _G_L_2102 = glam_release!(_G_L_2102, glam_args)
        _bucket_2095 = glam_release!(_bucket_2095, glam_args)
        _delta_2093 = glam_release!(_delta_2093, glam_args)
        _start_2094 = glam_release!(_start_2094, glam_args)
    else
        _condition_2117 = glam_release!(_condition_2117, glam_args)
        _init_arg_2170 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_2171 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_2170, _init_arg_2171, D, G, ) = kernel_ee30af26ce0e4e76b88af720de5298a7(D, G, _init_arg_2170, _init_arg_2171)
        _init_arg_2170 = glam_release!(_init_arg_2170, glam_args)
        _init_arg_2171 = glam_release!(_init_arg_2171, glam_args)
        _changed_2168 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2168, D, G, ) = kernel_494400652988434a8c11ba9ab18935ef(D, G, _changed_2168)
        while _changed_2168[]
            _changed_2168 = glam_release!(_changed_2168, glam_args)
            _D_prev_2122 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_2166 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_2167 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_prev_2122, _init_arg_2166, _init_arg_2167, D, D_new, G, ) = kernel_50801eabf0434da7bb3ed55d1b5b8f17(D, G, _D_prev_2122, D_new, _init_arg_2166, _init_arg_2167, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _init_arg_2166 = glam_release!(_init_arg_2166, glam_args)
            _init_arg_2167 = glam_release!(_init_arg_2167, glam_args)
            _changed_2164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_2122, _changed_2164, D, D_new, G, ) = kernel_5e71ff34eeb84937af13c885c97ff6fe(_D_prev_2122, D, D_new, G, _changed_2164)
            while _changed_2164[]
                _changed_2164 = glam_release!(_changed_2164, glam_args)
                _D_prev_2165 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_2123 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_new_2139 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_merged_2140 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_2164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_2122, _changed_2164, D, D_new, G, ) = kernel_e898c3a79a914ca0a9065e44d9113ab2(D, _D_prev_2122, G, D_new, _D_prev_2165, _active_2123, _D_new_new_2139, _D_new_merged_2140, _changed_2164, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_2122, 0), finch_size(_D_prev_2122, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_2123, 0), finch_size(_active_2123, 1), finch_size(_D_new_merged_2140, 0), finch_size(_D_new_merged_2140, 1))
                _D_new_new_2139 = glam_release!(_D_new_new_2139, glam_args)
                _D_prev_2165 = glam_release!(_D_prev_2165, glam_args)
                _active_2123 = glam_release!(_active_2123, glam_args)
            end
            _changed_2164 = glam_release!(_changed_2164, glam_args)
            break
        end
        _changed_2168 = glam_release!(_changed_2168, glam_args)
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
