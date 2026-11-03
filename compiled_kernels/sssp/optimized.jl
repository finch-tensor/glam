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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2191 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2191, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4ebc14c046404389a068bf0398066b75(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#2214 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2215 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2215, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_4fd9b2acd16149c493ccaaa64e34e892(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#2209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2210 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2213 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2205, #G_L#2202, #bucket#2195, #condition#2213, #delta#2193, #start#2194, D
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
    Finch.@finch_kernel function kernel_616a909a2e064414b35a2042ba2d3017(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2198, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2208, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_bc50ab5ae5344547bf71cb727dec7777(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2208, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_441af311e558403ba4c5d5f8f25a9c17(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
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
# arguments: ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active#2217, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_773ad89a1d894526b98a842773278b3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25)
        v13 .= Inf
        for v26 = 1:v14
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),0,Inf),Inf)
                v13[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),0,Inf)
            end
        end
        for v27 = 1:v25
            if !isequal(v13[v27],Inf)
                v0[v27] := v1[v27]
            end
        end
        return v0,v2,v3,v1,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 6
# arguments: #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2217_stored#2238 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2239 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2241 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2242 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2243 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active#2217, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #push_pull_condition#2243, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_e18d117964b44d4fa4575bcf7843062b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#2231 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2570 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2216, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2231, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_9f8eb08f9b7f4e4f83afa91f04ccee8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#2231 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2231, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_d61dfa5f848c4a62b7ac4938475eca60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2231_stored#2245 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_stored#2246 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2231 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2249 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2251 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2231, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #push_pull_condition#2251, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_97de9960fb994bdc898fd6eacc3d45e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #active_result#2231 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2716 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2216, ##D_reached#2199_new#2229, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2231, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_835979ab6234477eb9f72b8a3d9df569(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v29 = 1:v16
            if !isequal(v0[v29],Inf)
                v15 .= Inf
                for v30 = 1:v17
                    v15[] <<min>>= (ifelse(!isequal(v0[v29],Inf),0,Inf) + v1[Finch.follow(v30)] + v2[v30,v29])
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
# arguments: #active_result#2231 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##D_reached#2199_new#2229, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2231, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_af63fa2bf70d43908f07eb0ffd18f945(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #active_result#2231 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2237 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2199_merged#2230 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##G_L#2202_T#2237, ##G_L#2202_degree#2240, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2208, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_a0d6d5f8d13647b2955505b6a610c35c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v31)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#2196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2213 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2218, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2213, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ce640f45cb1241d29947322de1f50c15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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
# arguments: #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2208, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_706918e0d96f43748dc187e46754f9fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #G_H#2205, #G_L#2202, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_5a2d9a5a7f9749db807cc37ee479616f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_stored#2253 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2254 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2256 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2257 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2258 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #G_H#2205, #G_L#2202, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #push_pull_condition#2258, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_20adc20f8fbc4b94b68527568f3109ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3063 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_ff3aca58751546a1bd9d5dd1098b8e9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        for v32 = 1:v18
            v16 .= Inf
            for v33 = 1:v17
                v16[] <<min>>= (v0[Finch.follow(v33)] + v1[v33,v32])
            end
            if !isequal(v16[],Inf)
                v15[v32] <<min>>= v16[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 18
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_cc222579a0774277827282a7f76ce1f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2208, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_c55edc381cea45daab31dbf8e8693315(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32)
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
# arguments: ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active#2217, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_1921f80873a34a789727d62745625301(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v32)
        v16 .= Inf
        for v33 = 1:v17
            if !isequal(ifelse(!isequal(v0[v33],v1[v33]),0,Inf),Inf)
                v16[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],v1[v33]),0,Inf)
            end
        end
        for v34 = 1:v32
            if !isequal(v16[v34],Inf)
                v0[v34] := v1[v34]
            end
        end
        return v0,v2,v3,v4,v5,v6,v1,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 21
# arguments: #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2217_stored#2260 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2261 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2263 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2265 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active#2217, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #push_pull_condition#2265, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_cf64604695394437a947f39ea5a2a7d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#2224 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3331 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2224, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_c7493585ad5f4b44acfa76b664c1b24c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #active#2217 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#2224 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2224, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_1262aa9cdfb74cdea968569fad4ed21f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2224_stored#2267 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_stored#2268 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2224 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2269 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2271 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2272 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2273 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2224, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #push_pull_condition#2273, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_4925b92987a040c8b0cfdcea54dc7f85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #active_result#2224 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2222 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3507 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##D_reached#2199_new#2222, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2224, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_eac4a9c87cd5460f8e0a673bfea22733(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= Inf
        for v36 = 1:v19
            if !isequal(v0[v36],Inf)
                v18 .= Inf
                for v37 = 1:v20
                    v18[] <<min>>= (ifelse(!isequal(v0[v36],Inf),0,Inf) + v1[Finch.follow(v37)] + v2[v37,v36])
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
# arguments: #active_result#2224 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2222 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##D_reached#2199_new#2222, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2224, #bucket#2195, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_4e5da04514fc419581b802753a4a65e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #active_result#2224 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2222 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2216 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2199_merged#2223 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2216, ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2208, #delta#2193, #hi#2201, #lo#2200, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_5196f414410f4da08c5fb2c9f1146f6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v37,v38)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#2200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#2219 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active#2219, #bucket#2195, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v17 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_f33ef7d8cbe341ebb418acad19761a9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30)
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
            if !isequal(v15[v33],Inf)
                v3[v33] := v14[v33]
            end
        end
        return v3,v4,v5,v6,v7,v14,v8,v9,v10,v15,v11,v12,v13,v0
    end
end)

# block kernel 29
# arguments: #active#2219 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2219_stored#2275 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2278 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2280 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active#2219, #bucket#2195, #delta#2193, #push_pull_condition#2280, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_fbefa55624974d759cec85e007006c2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #active#2219 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#2228 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3738 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2228, #bucket#2195, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_c993528aa11d42a99d0e016ba95ae67e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #active#2219 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#2228 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2228, #bucket#2195, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_37d94488f46d47a886b9be4a5d091bef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#2228_stored#2282 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_stored#2283 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2228 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2284 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2286 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2287 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2288 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_frontier#2198, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2228, #bucket#2195, #delta#2193, #push_pull_condition#2288, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_bf1da43f9c3c4683b66ecba0d0cedcb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #active_result#2228 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2226 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3893 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2198_prev#2218, ##D_reached#2199_new#2226, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2228, #bucket#2195, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_af79b78b5af54c62aefe30e99e48b506(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v32 = 1:v16
            if !isequal(v0[v32],Inf)
                v15 .= Inf
                for v33 = 1:v17
                    v15[] <<min>>= (ifelse(!isequal(v0[v32],Inf),0,Inf) + v1[Finch.follow(v33)] + v2[v33,v32])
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
# arguments: #active_result#2228 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2198 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2226 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2198_prev#2218, ##D_reached#2199_new#2226, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #active_result#2228, #bucket#2195, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_d88f748ee77248d18942fbb3ecdcbfd4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #active_result#2228 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2199_new#2226 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2199 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#2195 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2194 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2198_prev#2218 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2205_T#2274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2205_degree#2277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#2202_T#2252 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2202_degree#2255 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#2205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2202 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2199_merged#2227 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#2196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2213 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2198_prev#2218, ##G_H#2205_T#2274, ##G_H#2205_degree#2277, ##G_L#2202_T#2252, ##G_L#2202_degree#2255, #D_reached#2199, #G_H#2205, #G_L#2202, #bucket#2195, #condition#2213, #delta#2193, #start#2194, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_0ca2f40f43514c40b42336c25fc0547c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v32)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2301 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2301, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_70cede785557403aba5518eaac8b0c01(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2299 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2299, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f660fce1b6de478aadccb79ec5f204b7(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 38
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#2220, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_0d2e37c7b64c4965a1f65358c478d9dc(v0,v1,v2,v3,v4,v6,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2298 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2220, #G_T#2289, #G_degree#2292, #init_arg#2298, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5008d7816a664913841acf0af7fc99fe(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v0,v4,v5
    end
end)

# block kernel 40
# arguments: #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2296 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2220, #G_T#2289, #G_degree#2292, #changed#2296, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1a697515cec1466db3188b1836aa0c98(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2297 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#2220, #D_prev#2297, #G_T#2289, #G_degree#2292, #active#2221, D, D_new, G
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
    Finch.@finch_kernel function kernel_e23a854b67a24299b39622184d41968c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v17)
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
        return v1,v6,v2,v3,v7,v0,v4,v5
    end
end)

# block kernel 42
# arguments: #active#2221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2221_stored#2290 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2297 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#2291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2293 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2295 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2220, #D_prev#2297, #G_T#2289, #G_degree#2292, #active#2221, #push_pull_condition#2295, D, D_new, G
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
    Finch.@finch_kernel function kernel_67d58bede3654833b0046abdf5475a06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #active#2221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2297 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#2234 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#4181 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_new_new#2234, #D_prev#2220, #D_prev#2297, #G_T#2289, #G_degree#2292, D, D_new, G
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
    Finch.@finch_kernel function kernel_b0d62f118d574dfdadda25917a1b1f5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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
# arguments: #active#2221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2297 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#2234 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_new_new#2234, #D_prev#2220, #D_prev#2297, #G_T#2289, #G_degree#2292, D, D_new, G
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
    Finch.@finch_kernel function kernel_cd5e36d478c14ece9abd5f6f1d78be03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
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
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#2234 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2297 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2220 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#2292 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#2235 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#2296 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#2220, #G_T#2289, #G_degree#2292, #changed#2296, D, D_new, G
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
    Finch.@finch_kernel function kernel_af9b48f624ba4e0b9e9acd1a7e98c99d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v20)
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
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function sssp(G, source)
    local _init_arg_2191, D, _ok_2214, _condition_2215, _total_2209, _count_2210, _delta_2193, _G_L_2202, _G_H_2205, _start_2194, _bucket_2195, _remaining_2196, _condition_2213, _lo_2200, _hi_2201, _D_frontier_2198, _count_2197, _condition_2208, __D_frontier_2198_prev_2216, _D_reached_2199, __G_L_2202_T_2237, __G_L_2202_degree_2240, _active_2217, __active_2217_stored_2238, _push_pull_degree_sum_2239, _push_pull_cost_2241, _push_pull_cost_2242, _push_pull_condition_2243, _active_result_2231, _short_circuit_2570, __active_result_2231_stored_2245, __D_frontier_2198_stored_2246, _push_pull_degree_sum_2247, _push_pull_cost_2249, _push_pull_cost_2250, _push_pull_condition_2251, __D_reached_2199_new_2229, _short_circuit_2716, __D_reached_2199_merged_2230, __D_frontier_2198_prev_2218, __G_L_2202_T_2252, __G_L_2202_degree_2255, __G_H_2205_T_2274, __G_H_2205_degree_2277, __D_frontier_2198_stored_2253, _push_pull_degree_sum_2254, _push_pull_cost_2256, _push_pull_cost_2257, _push_pull_condition_2258, _short_circuit_3063, __active_2217_stored_2260, _push_pull_degree_sum_2261, _push_pull_cost_2263, _push_pull_cost_2264, _push_pull_condition_2265, _active_result_2224, _short_circuit_3331, __active_result_2224_stored_2267, __D_frontier_2198_stored_2268, _push_pull_degree_sum_2269, _push_pull_cost_2271, _push_pull_cost_2272, _push_pull_condition_2273, __D_reached_2199_new_2222, _short_circuit_3507, __D_reached_2199_merged_2223, _active_2219, __active_2219_stored_2275, _push_pull_degree_sum_2276, _push_pull_cost_2278, _push_pull_cost_2279, _push_pull_condition_2280, _active_result_2228, _short_circuit_3738, __active_result_2228_stored_2282, __D_frontier_2198_stored_2283, _push_pull_degree_sum_2284, _push_pull_cost_2286, _push_pull_cost_2287, _push_pull_condition_2288, __D_reached_2199_new_2226, _short_circuit_3893, __D_reached_2199_merged_2227, _init_arg_2301, _changed_2299, _D_prev_2220, D_new, _G_T_2289, _G_degree_2292, _init_arg_2298, _changed_2296, _D_prev_2297, _active_2221, __active_2221_stored_2290, _push_pull_degree_sum_2291, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295, _D_new_new_2234, _short_circuit_4181, _D_new_merged_2235
    glam_args = (G, source, )
    _init_arg_2191 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2191, G, source, ) = kernel_4ebc14c046404389a068bf0398066b75(G, source, _init_arg_2191)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_2191[]))), Int(_init_arg_2191[])))
    _init_arg_2191 = glam_release!(_init_arg_2191, glam_args)
    _ok_2214 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2215 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2215, D, G, ) = kernel_4fd9b2acd16149c493ccaaa64e34e892(D, source, G, _ok_2214, _condition_2215, finch_size(G, 0), finch_size(G, 1))
    _ok_2214 = glam_release!(_ok_2214, glam_args)
    if _condition_2215[]
        _condition_2215 = glam_release!(_condition_2215, glam_args)
        _total_2209 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2210 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2193 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_L_2202 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _G_H_2205 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _start_2194 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _bucket_2195 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _remaining_2196 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_2213 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_G_H_2205, _G_L_2202, _bucket_2195, _condition_2213, _delta_2193, _start_2194, D, ) = kernel_616a909a2e064414b35a2042ba2d3017(G, D, _total_2209, _count_2210, _delta_2193, _G_L_2202, _G_H_2205, _start_2194, _bucket_2195, _remaining_2196, _condition_2213, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_2210 = glam_release!(_count_2210, glam_args)
        _remaining_2196 = glam_release!(_remaining_2196, glam_args)
        _total_2209 = glam_release!(_total_2209, glam_args)
        while _condition_2213[]
            _condition_2213 = glam_release!(_condition_2213, glam_args)
            _lo_2200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _hi_2201 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _count_2197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_frontier_2198, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2208, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_bc50ab5ae5344547bf71cb727dec7777(_start_2194, _bucket_2195, _delta_2193, D, _G_H_2205, _G_L_2202, _lo_2200, _hi_2201, _D_frontier_2198, _count_2197, _condition_2208, finch_size(D, 0), finch_size(_D_frontier_2198, 0))
            _count_2197 = glam_release!(_count_2197, glam_args)
            while _condition_2208[]
                _condition_2208 = glam_release!(_condition_2208, glam_args)
                __D_frontier_2198_prev_2216 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2198, 0), ))
                _D_reached_2199 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2198, 0), ))
                _count_2197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_frontier_2198_prev_2216, _D_frontier_2198 = _D_frontier_2198, __D_frontier_2198_prev_2216
                (__D_frontier_2198_prev_2216, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2208, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_441af311e558403ba4c5d5f8f25a9c17(_D_frontier_2198, _G_L_2202, _lo_2200, _hi_2201, D, _G_H_2205, _bucket_2195, _delta_2193, _start_2194, __D_frontier_2198_prev_2216, _D_reached_2199, _count_2197, _condition_2208, finch_size(_D_frontier_2198, 0), finch_size(_G_L_2202, 1), finch_size(__D_frontier_2198_prev_2216, 0), finch_size(_D_reached_2199, 0))
                _count_2197 = glam_release!(_count_2197, glam_args)
                __G_L_2202_T_2237 = glam_transpose(_G_L_2202)
                __G_L_2202_degree_2240 = glam_out_degree(_G_L_2202)
                while _condition_2208[]
                    _condition_2208 = glam_release!(_condition_2208, glam_args)
                    _active_2217 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_2198_prev_2216, 0), ))
                    (__D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_2217, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_773ad89a1d894526b98a842773278b3a(__D_frontier_2198_prev_2216, _D_frontier_2198, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _active_2217, finch_size(__D_frontier_2198_prev_2216, 0), finch_size(_active_2217, 0))
                    __active_2217_stored_2238 = glam_stored(_active_2217)
                    _push_pull_degree_sum_2239 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2241 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_2242 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2243 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_2217, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _push_pull_condition_2243, _start_2194, D, ) = kernel_e18d117964b44d4fa4575bcf7843062b(_active_2217, __G_L_2202_degree_2240, __G_L_2202_T_2237, __active_2217_stored_2238, _G_L_2202, __D_frontier_2198_prev_2216, _D_frontier_2198, _D_reached_2199, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _push_pull_degree_sum_2239, _push_pull_cost_2241, _push_pull_cost_2242, _push_pull_condition_2243, finch_size(_active_2217, 0))
                    __active_2217_stored_2238 = glam_release!(__active_2217_stored_2238, glam_args)
                    _push_pull_cost_2241 = glam_release!(_push_pull_cost_2241, glam_args)
                    _push_pull_cost_2242 = glam_release!(_push_pull_cost_2242, glam_args)
                    _push_pull_degree_sum_2239 = glam_release!(_push_pull_degree_sum_2239, glam_args)
                    if _push_pull_condition_2243[]
                        _push_pull_condition_2243 = glam_release!(_push_pull_condition_2243, glam_args)
                        _active_result_2231 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_L_2202_T_2237, 0), ))
                        _short_circuit_2570 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2231, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_9f8eb08f9b7f4e4f83afa91f04ccee8f(_active_2217, __G_L_2202_T_2237, __D_frontier_2198_prev_2216, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _active_result_2231, _short_circuit_2570, finch_size(_active_2217, 0), finch_size(__G_L_2202_T_2237, 0))
                        _active_2217 = glam_release!(_active_2217, glam_args)
                        _short_circuit_2570 = glam_release!(_short_circuit_2570, glam_args)
                    else
                        _push_pull_condition_2243 = glam_release!(_push_pull_condition_2243, glam_args)
                        _active_result_2231 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2202, 1), ))
                        (__D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2231, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_d61dfa5f848c4a62b7ac4938475eca60(_active_2217, _G_L_2202, __D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _active_result_2231, finch_size(_active_2217, 0), finch_size(_G_L_2202, 1))
                        _active_2217 = glam_release!(_active_2217, glam_args)
                    end
                    __active_result_2231_stored_2245 = glam_stored(_active_result_2231)
                    __D_frontier_2198_stored_2246 = glam_stored(_D_frontier_2198)
                    _push_pull_degree_sum_2247 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2249 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_2250 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2231, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _push_pull_condition_2251, _start_2194, D, ) = kernel_97de9960fb994bdc898fd6eacc3d45e1(_D_frontier_2198, __G_L_2202_degree_2240, __active_result_2231_stored_2245, __G_L_2202_T_2237, __D_frontier_2198_stored_2246, _G_L_2202, __D_frontier_2198_prev_2216, _D_reached_2199, _G_H_2205, _active_result_2231, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _push_pull_degree_sum_2247, _push_pull_cost_2249, _push_pull_cost_2250, _push_pull_condition_2251, finch_size(_D_frontier_2198, 0))
                    __D_frontier_2198_stored_2246 = glam_release!(__D_frontier_2198_stored_2246, glam_args)
                    __active_result_2231_stored_2245 = glam_release!(__active_result_2231_stored_2245, glam_args)
                    _push_pull_cost_2249 = glam_release!(_push_pull_cost_2249, glam_args)
                    _push_pull_cost_2250 = glam_release!(_push_pull_cost_2250, glam_args)
                    _push_pull_degree_sum_2247 = glam_release!(_push_pull_degree_sum_2247, glam_args)
                    if _push_pull_condition_2251[]
                        _push_pull_condition_2251 = glam_release!(_push_pull_condition_2251, glam_args)
                        __D_reached_2199_new_2229 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2231, 0), ))
                        _short_circuit_2716 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2198_prev_2216, __D_reached_2199_new_2229, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2231, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_835979ab6234477eb9f72b8a3d9df569(_active_result_2231, _D_frontier_2198, __G_L_2202_T_2237, __D_frontier_2198_prev_2216, __G_L_2202_degree_2240, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, __D_reached_2199_new_2229, _short_circuit_2716, finch_size(_active_result_2231, 0), finch_size(_D_frontier_2198, 0))
                        _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                        _short_circuit_2716 = glam_release!(_short_circuit_2716, glam_args)
                    else
                        _push_pull_condition_2251 = glam_release!(_push_pull_condition_2251, glam_args)
                        __D_reached_2199_new_2229 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2231, 0), ))
                        (__D_frontier_2198_prev_2216, __D_reached_2199_new_2229, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2231, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_af63fa2bf70d43908f07eb0ffd18f945(_active_result_2231, _D_frontier_2198, _G_L_2202, __D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_reached_2199, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, __D_reached_2199_new_2229, finch_size(_active_result_2231, 0), finch_size(_D_frontier_2198, 0))
                        _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                    end
                    __D_reached_2199_merged_2230 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2231, 0), ))
                    _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2231, 0), ))
                    _count_2197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_2199, glam_args)
                    (__D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2208, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_a0d6d5f8d13647b2955505b6a610c35c(_active_result_2231, __D_reached_2199_new_2229, _D_reached_2199, _lo_2200, _hi_2201, D, __D_frontier_2198_prev_2216, __G_L_2202_T_2237, __G_L_2202_degree_2240, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, __D_reached_2199_merged_2230, _D_frontier_2198, _count_2197, _condition_2208, finch_size(_active_result_2231, 0), finch_size(__D_reached_2199_merged_2230, 0), finch_size(_D_frontier_2198, 0))
                    __D_reached_2199_new_2229 = glam_release!(__D_reached_2199_new_2229, glam_args)
                    _active_result_2231 = glam_release!(_active_result_2231, glam_args)
                    _count_2197 = glam_release!(_count_2197, glam_args)
                end
                _condition_2208 = glam_release!(_condition_2208, glam_args)
                break
            end
            _condition_2208 = glam_release!(_condition_2208, glam_args)
            _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _D_reached_2199 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
            _remaining_2196 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2213 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_frontier_2198_prev_2218, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2213, _delta_2193, _start_2194, D, ) = kernel_ce640f45cb1241d29947322de1f50c15(D, _lo_2200, _hi_2201, _G_H_2205, _bucket_2195, _start_2194, _delta_2193, _G_L_2202, _D_frontier_2198, _D_reached_2199, _remaining_2196, _condition_2213, finch_size(D, 0), finch_size(_G_H_2205, 1), finch_size(_D_frontier_2198, 0), finch_size(_D_reached_2199, 0))
            _hi_2201 = glam_release!(_hi_2201, glam_args)
            _lo_2200 = glam_release!(_lo_2200, glam_args)
            _remaining_2196 = glam_release!(_remaining_2196, glam_args)
            __G_L_2202_T_2252 = glam_transpose(_G_L_2202)
            __G_L_2202_degree_2255 = glam_out_degree(_G_L_2202)
            __G_H_2205_T_2274 = glam_transpose(_G_H_2205)
            __G_H_2205_degree_2277 = glam_out_degree(_G_H_2205)
            while _condition_2213[]
                _condition_2213 = glam_release!(_condition_2213, glam_args)
                _lo_2200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2201 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _count_2197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2208, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_706918e0d96f43748dc187e46754f9fb(_start_2194, _bucket_2195, _delta_2193, D, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _lo_2200, _hi_2201, _D_frontier_2198, _count_2197, _condition_2208, finch_size(D, 0), finch_size(_D_frontier_2198, 0))
                _count_2197 = glam_release!(_count_2197, glam_args)
                while _condition_2208[]
                    _condition_2208 = glam_release!(_condition_2208, glam_args)
                    __D_frontier_2198_prev_2216 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_2198, 0), ))
                    (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_5a2d9a5a7f9749db807cc37ee479616f(_D_frontier_2198, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, __D_frontier_2198_prev_2216, finch_size(_D_frontier_2198, 0))
                    _D_reached_2199 = glam_release!(_D_reached_2199, glam_args)
                    __D_frontier_2198_stored_2253 = glam_stored(_D_frontier_2198)
                    _push_pull_degree_sum_2254 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2256 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_2257 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2258 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _push_pull_condition_2258, _start_2194, D, ) = kernel_20adc20f8fbc4b94b68527568f3109ab(_D_frontier_2198, __G_L_2202_degree_2255, __G_L_2202_T_2252, __D_frontier_2198_stored_2253, _G_L_2202, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _push_pull_degree_sum_2254, _push_pull_cost_2256, _push_pull_cost_2257, _push_pull_condition_2258, finch_size(_D_frontier_2198, 0))
                    __D_frontier_2198_stored_2253 = glam_release!(__D_frontier_2198_stored_2253, glam_args)
                    _push_pull_cost_2256 = glam_release!(_push_pull_cost_2256, glam_args)
                    _push_pull_cost_2257 = glam_release!(_push_pull_cost_2257, glam_args)
                    _push_pull_degree_sum_2254 = glam_release!(_push_pull_degree_sum_2254, glam_args)
                    if _push_pull_condition_2258[]
                        _push_pull_condition_2258 = glam_release!(_push_pull_condition_2258, glam_args)
                        _D_reached_2199 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_L_2202_T_2252, 0), ))
                        _short_circuit_3063 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_ff3aca58751546a1bd9d5dd1098b8e9c(_D_frontier_2198, __G_L_2202_T_2252, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_degree_2255, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _D_reached_2199, _short_circuit_3063, finch_size(_D_frontier_2198, 0), finch_size(__G_L_2202_T_2252, 0))
                        _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                        _short_circuit_3063 = glam_release!(_short_circuit_3063, glam_args)
                    else
                        _push_pull_condition_2258 = glam_release!(_push_pull_condition_2258, glam_args)
                        _D_reached_2199 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2202, 1), ))
                        (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_cc222579a0774277827282a7f76ce1f4(_D_frontier_2198, _G_L_2202, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _D_reached_2199, finch_size(_D_frontier_2198, 0), finch_size(_G_L_2202, 1))
                        _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                    end
                    _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_reached_2199, 0), ))
                    _count_2197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2208, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_c55edc381cea45daab31dbf8e8693315(_D_reached_2199, _lo_2200, _hi_2201, D, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, _D_frontier_2198, _count_2197, _condition_2208, finch_size(_D_reached_2199, 0), finch_size(_D_frontier_2198, 0))
                    _count_2197 = glam_release!(_count_2197, glam_args)
                    while _condition_2208[]
                        _condition_2208 = glam_release!(_condition_2208, glam_args)
                        _active_2217 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_2198_prev_2216, 0), ))
                        (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_2217, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_1921f80873a34a789727d62745625301(__D_frontier_2198_prev_2216, _D_frontier_2198, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _active_2217, finch_size(__D_frontier_2198_prev_2216, 0), finch_size(_active_2217, 0))
                        __active_2217_stored_2260 = glam_stored(_active_2217)
                        _push_pull_degree_sum_2261 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2263 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_2264 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2265 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_2217, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _push_pull_condition_2265, _start_2194, D, ) = kernel_cf64604695394437a947f39ea5a2a7d2(_active_2217, __G_L_2202_degree_2255, __G_L_2202_T_2252, __active_2217_stored_2260, _G_L_2202, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, _D_frontier_2198, _D_reached_2199, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _push_pull_degree_sum_2261, _push_pull_cost_2263, _push_pull_cost_2264, _push_pull_condition_2265, finch_size(_active_2217, 0))
                        __active_2217_stored_2260 = glam_release!(__active_2217_stored_2260, glam_args)
                        _push_pull_cost_2263 = glam_release!(_push_pull_cost_2263, glam_args)
                        _push_pull_cost_2264 = glam_release!(_push_pull_cost_2264, glam_args)
                        _push_pull_degree_sum_2261 = glam_release!(_push_pull_degree_sum_2261, glam_args)
                        if _push_pull_condition_2265[]
                            _push_pull_condition_2265 = glam_release!(_push_pull_condition_2265, glam_args)
                            _active_result_2224 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_L_2202_T_2252, 0), ))
                            _short_circuit_3331 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2224, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_c7493585ad5f4b44acfa76b664c1b24c(_active_2217, __G_L_2202_T_2252, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _active_result_2224, _short_circuit_3331, finch_size(_active_2217, 0), finch_size(__G_L_2202_T_2252, 0))
                            _active_2217 = glam_release!(_active_2217, glam_args)
                            _short_circuit_3331 = glam_release!(_short_circuit_3331, glam_args)
                        else
                            _push_pull_condition_2265 = glam_release!(_push_pull_condition_2265, glam_args)
                            _active_result_2224 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2202, 1), ))
                            (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2224, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_1262aa9cdfb74cdea968569fad4ed21f(_active_2217, _G_L_2202, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _active_result_2224, finch_size(_active_2217, 0), finch_size(_G_L_2202, 1))
                            _active_2217 = glam_release!(_active_2217, glam_args)
                        end
                        __active_result_2224_stored_2267 = glam_stored(_active_result_2224)
                        __D_frontier_2198_stored_2268 = glam_stored(_D_frontier_2198)
                        _push_pull_degree_sum_2269 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2271 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_2272 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2273 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2224, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _push_pull_condition_2273, _start_2194, D, ) = kernel_4925b92987a040c8b0cfdcea54dc7f85(_D_frontier_2198, __G_L_2202_degree_2255, __active_result_2224_stored_2267, __G_L_2202_T_2252, __D_frontier_2198_stored_2268, _G_L_2202, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, _D_reached_2199, _G_H_2205, _active_result_2224, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, _push_pull_degree_sum_2269, _push_pull_cost_2271, _push_pull_cost_2272, _push_pull_condition_2273, finch_size(_D_frontier_2198, 0))
                        __D_frontier_2198_stored_2268 = glam_release!(__D_frontier_2198_stored_2268, glam_args)
                        __active_result_2224_stored_2267 = glam_release!(__active_result_2224_stored_2267, glam_args)
                        _push_pull_cost_2271 = glam_release!(_push_pull_cost_2271, glam_args)
                        _push_pull_cost_2272 = glam_release!(_push_pull_cost_2272, glam_args)
                        _push_pull_degree_sum_2269 = glam_release!(_push_pull_degree_sum_2269, glam_args)
                        if _push_pull_condition_2273[]
                            _push_pull_condition_2273 = glam_release!(_push_pull_condition_2273, glam_args)
                            __D_reached_2199_new_2222 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2224, 0), ))
                            _short_circuit_3507 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __D_reached_2199_new_2222, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2224, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_eac4a9c87cd5460f8e0a673bfea22733(_active_result_2224, _D_frontier_2198, __G_L_2202_T_2252, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, __D_reached_2199_new_2222, _short_circuit_3507, finch_size(_active_result_2224, 0), finch_size(_D_frontier_2198, 0))
                            _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                            _short_circuit_3507 = glam_release!(_short_circuit_3507, glam_args)
                        else
                            _push_pull_condition_2273 = glam_release!(_push_pull_condition_2273, glam_args)
                            __D_reached_2199_new_2222 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2224, 0), ))
                            (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __D_reached_2199_new_2222, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2224, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_4e5da04514fc419581b802753a4a65e3(_active_result_2224, _D_frontier_2198, _G_L_2202, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _bucket_2195, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, __D_reached_2199_new_2222, finch_size(_active_result_2224, 0), finch_size(_D_frontier_2198, 0))
                            _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                        end
                        __D_reached_2199_merged_2223 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2224, 0), ))
                        _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2224, 0), ))
                        _count_2197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2199, glam_args)
                        (__D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2208, _delta_2193, _hi_2201, _lo_2200, _start_2194, D, ) = kernel_5196f414410f4da08c5fb2c9f1146f6a(_active_result_2224, __D_reached_2199_new_2222, _D_reached_2199, _lo_2200, _hi_2201, D, __D_frontier_2198_prev_2216, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, __D_reached_2199_merged_2223, _D_frontier_2198, _count_2197, _condition_2208, finch_size(_active_result_2224, 0), finch_size(__D_reached_2199_merged_2223, 0), finch_size(_D_frontier_2198, 0))
                        __D_reached_2199_new_2222 = glam_release!(__D_reached_2199_new_2222, glam_args)
                        _active_result_2224 = glam_release!(_active_result_2224, glam_args)
                        _count_2197 = glam_release!(_count_2197, glam_args)
                    end
                    _condition_2208 = glam_release!(_condition_2208, glam_args)
                    break
                end
                _condition_2208 = glam_release!(_condition_2208, glam_args)
                _D_frontier_2198 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _active_2219 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_2219, _bucket_2195, _delta_2193, _start_2194, D, ) = kernel_f33ef7d8cbe341ebb418acad19761a9d(D, _lo_2200, _hi_2201, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, _D_frontier_2198, _active_2219, finch_size(D, 0), finch_size(__D_frontier_2198_prev_2218, 0), finch_size(_active_2219, 0))
                _hi_2201 = glam_release!(_hi_2201, glam_args)
                _lo_2200 = glam_release!(_lo_2200, glam_args)
                __active_2219_stored_2275 = glam_stored(_active_2219)
                _push_pull_degree_sum_2276 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_2278 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_2279 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2280 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_2219, _bucket_2195, _delta_2193, _push_pull_condition_2280, _start_2194, D, ) = kernel_fbefa55624974d759cec85e007006c2a(_active_2219, __G_H_2205_degree_2277, __G_H_2205_T_2274, __active_2219_stored_2275, _G_H_2205, __D_frontier_2198_prev_2218, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, D, _push_pull_degree_sum_2276, _push_pull_cost_2278, _push_pull_cost_2279, _push_pull_condition_2280, finch_size(_active_2219, 0))
                __active_2219_stored_2275 = glam_release!(__active_2219_stored_2275, glam_args)
                _push_pull_cost_2278 = glam_release!(_push_pull_cost_2278, glam_args)
                _push_pull_cost_2279 = glam_release!(_push_pull_cost_2279, glam_args)
                _push_pull_degree_sum_2276 = glam_release!(_push_pull_degree_sum_2276, glam_args)
                if _push_pull_condition_2280[]
                    _push_pull_condition_2280 = glam_release!(_push_pull_condition_2280, glam_args)
                    _active_result_2228 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__G_H_2205_T_2274, 0), ))
                    _short_circuit_3738 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2228, _bucket_2195, _delta_2193, _start_2194, D, ) = kernel_c993528aa11d42a99d0e016ba95ae67e(_active_2219, __G_H_2205_T_2274, __D_frontier_2198_prev_2218, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, D, _active_result_2228, _short_circuit_3738, finch_size(_active_2219, 0), finch_size(__G_H_2205_T_2274, 0))
                    _active_2219 = glam_release!(_active_2219, glam_args)
                    _short_circuit_3738 = glam_release!(_short_circuit_3738, glam_args)
                else
                    _push_pull_condition_2280 = glam_release!(_push_pull_condition_2280, glam_args)
                    _active_result_2228 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_2205, 1), ))
                    (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2228, _bucket_2195, _delta_2193, _start_2194, D, ) = kernel_37d94488f46d47a886b9be4a5d091bef(_active_2219, _G_H_2205, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, D, _active_result_2228, finch_size(_active_2219, 0), finch_size(_G_H_2205, 1))
                    _active_2219 = glam_release!(_active_2219, glam_args)
                end
                __active_result_2228_stored_2282 = glam_stored(_active_result_2228)
                __D_frontier_2198_stored_2283 = glam_stored(_D_frontier_2198)
                _push_pull_degree_sum_2284 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_2286 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_2287 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2288 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_frontier_2198, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2228, _bucket_2195, _delta_2193, _push_pull_condition_2288, _start_2194, D, ) = kernel_bf1da43f9c3c4683b66ecba0d0cedcb3(_D_frontier_2198, __G_H_2205_degree_2277, __active_result_2228_stored_2282, __G_H_2205_T_2274, __D_frontier_2198_stored_2283, _G_H_2205, __D_frontier_2198_prev_2218, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_L_2202, _active_result_2228, _bucket_2195, _delta_2193, _start_2194, D, _push_pull_degree_sum_2284, _push_pull_cost_2286, _push_pull_cost_2287, _push_pull_condition_2288, finch_size(_D_frontier_2198, 0))
                __D_frontier_2198_stored_2283 = glam_release!(__D_frontier_2198_stored_2283, glam_args)
                __active_result_2228_stored_2282 = glam_release!(__active_result_2228_stored_2282, glam_args)
                _push_pull_cost_2286 = glam_release!(_push_pull_cost_2286, glam_args)
                _push_pull_cost_2287 = glam_release!(_push_pull_cost_2287, glam_args)
                _push_pull_degree_sum_2284 = glam_release!(_push_pull_degree_sum_2284, glam_args)
                if _push_pull_condition_2288[]
                    _push_pull_condition_2288 = glam_release!(_push_pull_condition_2288, glam_args)
                    __D_reached_2199_new_2226 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2228, 0), ))
                    _short_circuit_3893 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_frontier_2198_prev_2218, __D_reached_2199_new_2226, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2228, _bucket_2195, _delta_2193, _start_2194, D, ) = kernel_af79b78b5af54c62aefe30e99e48b506(_active_result_2228, _D_frontier_2198, __G_H_2205_T_2274, __D_frontier_2198_prev_2218, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, D, __D_reached_2199_new_2226, _short_circuit_3893, finch_size(_active_result_2228, 0), finch_size(_D_frontier_2198, 0))
                    _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                    _short_circuit_3893 = glam_release!(_short_circuit_3893, glam_args)
                else
                    _push_pull_condition_2288 = glam_release!(_push_pull_condition_2288, glam_args)
                    __D_reached_2199_new_2226 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2228, 0), ))
                    (__D_frontier_2198_prev_2218, __D_reached_2199_new_2226, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _active_result_2228, _bucket_2195, _delta_2193, _start_2194, D, ) = kernel_d88f748ee77248d18942fbb3ecdcbfd4(_active_result_2228, _D_frontier_2198, _G_H_2205, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_L_2202, _bucket_2195, _delta_2193, _start_2194, D, __D_reached_2199_new_2226, finch_size(_active_result_2228, 0), finch_size(_D_frontier_2198, 0))
                    _D_frontier_2198 = glam_release!(_D_frontier_2198, glam_args)
                end
                __D_reached_2199_merged_2227 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_2228, 0), ))
                _remaining_2196 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2213 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(_D_reached_2199, glam_args)
                (__D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _D_reached_2199, _G_H_2205, _G_L_2202, _bucket_2195, _condition_2213, _delta_2193, _start_2194, D, ) = kernel_0ca2f40f43514c40b42336c25fc0547c(_active_result_2228, __D_reached_2199_new_2226, _D_reached_2199, D, _bucket_2195, _start_2194, _delta_2193, __D_frontier_2198_prev_2218, __G_H_2205_T_2274, __G_H_2205_degree_2277, __G_L_2202_T_2252, __G_L_2202_degree_2255, _G_H_2205, _G_L_2202, __D_reached_2199_merged_2227, _remaining_2196, _condition_2213, finch_size(_active_result_2228, 0), finch_size(D, 0), finch_size(__D_reached_2199_merged_2227, 0))
                __D_reached_2199_new_2226 = glam_release!(__D_reached_2199_new_2226, glam_args)
                _active_result_2228 = glam_release!(_active_result_2228, glam_args)
                _remaining_2196 = glam_release!(_remaining_2196, glam_args)
            end
            _condition_2213 = glam_release!(_condition_2213, glam_args)
            break
        end
        _condition_2213 = glam_release!(_condition_2213, glam_args)
        _G_H_2205 = glam_release!(_G_H_2205, glam_args)
        _G_L_2202 = glam_release!(_G_L_2202, glam_args)
        _bucket_2195 = glam_release!(_bucket_2195, glam_args)
        _delta_2193 = glam_release!(_delta_2193, glam_args)
        _start_2194 = glam_release!(_start_2194, glam_args)
    else
        _condition_2215 = glam_release!(_condition_2215, glam_args)
        _init_arg_2301 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_2301, D, G, ) = kernel_70cede785557403aba5518eaac8b0c01(D, G, _init_arg_2301)
        _init_arg_2301 = glam_release!(_init_arg_2301, glam_args)
        _changed_2299 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2299, D, G, ) = kernel_f660fce1b6de478aadccb79ec5f204b7(D, G, _changed_2299)
        while _changed_2299[]
            _changed_2299 = glam_release!(_changed_2299, glam_args)
            _D_prev_2220 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            (_D_prev_2220, D, D_new, G, ) = kernel_0d2e37c7b64c4965a1f65358c478d9dc(D, G, _D_prev_2220, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _G_T_2289 = glam_transpose(G)
            _G_degree_2292 = glam_out_degree(G)
            _init_arg_2298 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_2220, _G_T_2289, _G_degree_2292, _init_arg_2298, D, D_new, G, ) = kernel_5008d7816a664913841acf0af7fc99fe(D, _D_prev_2220, _G_T_2289, _G_degree_2292, D_new, G, _init_arg_2298)
            _init_arg_2298 = glam_release!(_init_arg_2298, glam_args)
            _changed_2296 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_2220, _G_T_2289, _G_degree_2292, _changed_2296, D, D_new, G, ) = kernel_1a697515cec1466db3188b1836aa0c98(_D_prev_2220, _G_T_2289, _G_degree_2292, D, D_new, G, _changed_2296)
            while _changed_2296[]
                _changed_2296 = glam_release!(_changed_2296, glam_args)
                _D_prev_2297 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                _active_2221 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                (_D_prev_2220, _D_prev_2297, _G_T_2289, _G_degree_2292, _active_2221, D, D_new, G, ) = kernel_e23a854b67a24299b39622184d41968c(D, _D_prev_2220, _G_T_2289, _G_degree_2292, D_new, G, _D_prev_2297, _active_2221, finch_size(D, 0), finch_size(_D_prev_2220, 0), finch_size(_active_2221, 0))
                __active_2221_stored_2290 = glam_stored(_active_2221)
                _push_pull_degree_sum_2291 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_2293 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_2294 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2295 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_2220, _D_prev_2297, _G_T_2289, _G_degree_2292, _active_2221, _push_pull_condition_2295, D, D_new, G, ) = kernel_67d58bede3654833b0046abdf5475a06(_active_2221, D, _G_degree_2292, _G_T_2289, __active_2221_stored_2290, G, _D_prev_2220, _D_prev_2297, D_new, _push_pull_degree_sum_2291, _push_pull_cost_2293, _push_pull_cost_2294, _push_pull_condition_2295, finch_size(_active_2221, 0))
                __active_2221_stored_2290 = glam_release!(__active_2221_stored_2290, glam_args)
                _push_pull_cost_2293 = glam_release!(_push_pull_cost_2293, glam_args)
                _push_pull_cost_2294 = glam_release!(_push_pull_cost_2294, glam_args)
                _push_pull_degree_sum_2291 = glam_release!(_push_pull_degree_sum_2291, glam_args)
                if _push_pull_condition_2295[]
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _D_new_new_2234 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_T_2289, 0), ))
                    _short_circuit_4181 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_new_new_2234, _D_prev_2220, _D_prev_2297, _G_T_2289, _G_degree_2292, D, D_new, G, ) = kernel_b0d62f118d574dfdadda25917a1b1f5c(_active_2221, D, _G_T_2289, _D_prev_2220, _D_prev_2297, _G_degree_2292, D_new, G, _D_new_new_2234, _short_circuit_4181, finch_size(_active_2221, 0), finch_size(_G_T_2289, 0))
                    _active_2221 = glam_release!(_active_2221, glam_args)
                    _short_circuit_4181 = glam_release!(_short_circuit_4181, glam_args)
                else
                    _push_pull_condition_2295 = glam_release!(_push_pull_condition_2295, glam_args)
                    _D_new_new_2234 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), ))
                    (_D_new_new_2234, _D_prev_2220, _D_prev_2297, _G_T_2289, _G_degree_2292, D, D_new, G, ) = kernel_cd5e36d478c14ece9abd5f6f1d78be03(_active_2221, D, G, _D_prev_2220, _D_prev_2297, _G_T_2289, _G_degree_2292, D_new, _D_new_new_2234, finch_size(_active_2221, 0), finch_size(G, 1))
                    _active_2221 = glam_release!(_active_2221, glam_args)
                end
                _D_new_merged_2235 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), ))
                _changed_2296 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_2220, _G_T_2289, _G_degree_2292, _changed_2296, D, D_new, G, ) = kernel_af9b48f624ba4e0b9e9acd1a7e98c99d(D_new, _D_new_new_2234, D, _D_prev_2297, _D_prev_2220, _G_T_2289, _G_degree_2292, G, _D_new_merged_2235, _changed_2296, finch_size(D_new, 0), finch_size(D, 0), finch_size(_D_new_merged_2235, 0))
                _D_new_new_2234 = glam_release!(_D_new_new_2234, glam_args)
                _D_prev_2297 = glam_release!(_D_prev_2297, glam_args)
            end
            _changed_2296 = glam_release!(_changed_2296, glam_args)
            break
        end
        _changed_2299 = glam_release!(_changed_2299, glam_args)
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
