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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#829 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#830, D, G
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
    Finch.@finch_kernel function kernel_06ece00a8b314a66aa8806a3fa109b25(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#823 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#818, #G_L#815, #bucket#808, #condition#828, #delta#806, #start#807, D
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
    Finch.@finch_kernel function kernel_d5a2a165039d43a99fa4115ec864ba54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#811, #G_H#818, #G_L#815, #bucket#808, #condition#821, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f387d3cc227842f5a7116375d16b01fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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
# arguments: #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#821, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_b0c0704d10104028bb904594a07865f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v21,v22,v23,v24)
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
# arguments: ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#856 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#857 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#858 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#860 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, ##G_L#815_T#856, ##G_L#815_stored#857, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active#832, #bucket#808, #delta#806, #hi#814, #lo#813, #push_pull_condition#860, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_c153ab9a7b9c49ec99bf76e78be6780b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v31,v32)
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
                if !isequal(v13[v36,v35],Inf)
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
# arguments: #active#832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#856 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#857 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#847 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1134 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#811_prev#831, ##G_L#815_T#856, ##G_L#815_stored#857, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active_result#847, #bucket#808, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_b3694962dc714e9aa65638a5c2a2fda9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #active#832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#856 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#857 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#847 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#811_prev#831, ##G_L#815_T#856, ##G_L#815_stored#857, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active_result#847, #bucket#808, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_953b804c993c4e5585f8bbd5540c6a98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: #active_result#847 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#856 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#857 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#812_new#845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#812_merged#846 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, ##G_L#815_T#856, ##G_L#815_stored#857, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#821, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_b2cd66b9763645c48179abb933f8fe08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v36,v37)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#833, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#828, #delta#806, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_586d94335775481d9704db75b2247f71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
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
# arguments: #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#821, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_14d3dc3a634447e2a458a62b933b0840(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v31,v32)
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
# arguments: #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#863 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #G_H#818, #G_L#815, #bucket#808, #delta#806, #hi#814, #lo#813, #push_pull_condition#865, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_1f23e3dd891d40a4b4f3b4fd5ce09605(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= Inf
        for v34 = 1:v18
            for v35 = 1:v19
                if !isequal(v0[v35,v34],Inf)
                    v14[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= (finch_size(v0,0) * finch_size(v1,0))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((finch_size(v0,0) * min(finch_size(v0,1),finch_size(v2,0))) * (v3[] / max(min(finch_size(v0,1),finch_size(v2,0)),1)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v14,v4,v5,v6,v1,v3,v0,v7,v2,v8,v9,v10,v11,v17,v12,v13
    end
end)

# block kernel 11
# arguments: #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1476 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_4c76f974e2804317bed314e93879f507(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        for v35 = 1:v17
            for v36 = 1:v19
                v16 .= Inf
                for v37 = 1:v18
                    v16[] <<min>>= (v0[Finch.follow(v37),v35] + v1[v37,v36])
                end
                if !isequal(v16[],Inf)
                    v15[v36,v35] <<min>>= v16[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 12
# arguments: #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_3d7b49d53f2f495e9ef7e7753e458a14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

# block kernel 13
# arguments: #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#821, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_0ac0f94bb6554566a67f5aa8e8fc5df7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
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

# block kernel 14
# arguments: ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#868 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#870 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active#832, #bucket#808, #delta#806, #hi#814, #lo#813, #push_pull_condition#870, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_d4a01cdf1d0f4e14985862fd5a70975a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v38,v39)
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
                if !isequal(v16[v43,v42],Inf)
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

# block kernel 15
# arguments: #active#832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#839 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1709 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active_result#839, #bucket#808, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_517bfd7ed4c54db2b5b29610f28f2418(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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

# block kernel 16
# arguments: #active#832 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#839 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active_result#839, #bucket#808, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_8abf58bd4abf4e04982162d4f7418ce0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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

# block kernel 17
# arguments: #active_result#839 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#831 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#812_new#837 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#812_merged#838 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#810 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#831, ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#821, #delta#806, #hi#814, #lo#813, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_17973b575e104356a5d9519db712fa9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v43,v44)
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

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#834 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#873 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#875 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active#834, #bucket#808, #delta#806, #push_pull_condition#875, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_41b28aabd6ff49c8a073d97866848d71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v35,v36)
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
                if !isequal(v15[v42,v41],Inf)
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

# block kernel 19
# arguments: #active#834 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#844 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#1911 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active_result#844, #bucket#808, #delta#806, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_57ce14d553204ac48bfcfee9f9e4b764(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 20
# arguments: #active#834 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active_result#844 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_frontier#811, #D_reached#812, #G_H#818, #G_L#815, #active_result#844, #bucket#808, #delta#806, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_2a018ef1cbf04f43bb61ed350c0a3a2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

# block kernel 21
# arguments: #active_result#844 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#818 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#808 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#807 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#811_prev#833 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_T#871 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#818_stored#872 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#815_T#861 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#815_stored#862 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#815 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#812_new#842 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#812_merged#843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#809 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#811_prev#833, ##G_H#818_T#871, ##G_H#818_stored#872, ##G_L#815_T#861, ##G_L#815_stored#862, #D_reached#812, #G_H#818, #G_L#815, #bucket#808, #condition#828, #delta#806, #start#807, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_91312d4adf7a4e3eb4a321006702af25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27,v38,v39)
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

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#882 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#883 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#882, #init_arg#883, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b7997cf6da3f4cb28ad0877753d96dbb(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v0,v1
    end
end)

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#880, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bf7fe5b6c0e14117bb208c340d7251f7(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 24
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#878 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#879 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#835, #init_arg#878, #init_arg#879, D, D_new, G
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
    Finch.@finch_kernel function kernel_357923ac52d64834bfe8327794f88512(v0,v1,v2,v3,v4,v5,v6,v7,v9,v12,v13)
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

# block kernel 25
# arguments: #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#835, #changed#876, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f844b85189d64856b857b94e02813d60(v0,v1,v2,v3,v4)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v2,v3
    end
end)

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#877 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#836 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#852 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#853 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#835, #changed#876, D, D_new, G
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
    Finch.@finch_kernel function kernel_9150233fb46f40db882e71f9723a0c39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v19,v20,v23,v24)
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
    local D, _ok_829, _condition_830, _total_822, _count_823, _delta_806, _G_L_815, _G_H_818, _start_807, _bucket_808, _remaining_809, _condition_828, _lo_813, _hi_814, _D_frontier_811, _count_810, _condition_821, __D_frontier_811_prev_831, _D_reached_812, __G_L_815_T_856, __G_L_815_stored_857, _active_832, _push_pull_cost_858, _push_pull_cost_859, _push_pull_condition_860, _active_result_847, _short_circuit_1134, __D_reached_812_new_845, __D_reached_812_merged_846, __D_frontier_811_prev_833, __G_L_815_T_861, __G_L_815_stored_862, __G_H_818_T_871, __G_H_818_stored_872, _push_pull_cost_863, _push_pull_cost_864, _push_pull_condition_865, _short_circuit_1476, _push_pull_cost_868, _push_pull_cost_869, _push_pull_condition_870, _active_result_839, _short_circuit_1709, __D_reached_812_new_837, __D_reached_812_merged_838, _active_834, _push_pull_cost_873, _push_pull_cost_874, _push_pull_condition_875, _active_result_844, _short_circuit_1911, __D_reached_812_new_842, __D_reached_812_merged_843, _init_arg_882, _init_arg_883, _changed_880, _D_prev_835, D_new, _init_arg_878, _init_arg_879, _changed_876, _D_prev_877, _active_836, _D_new_new_852, _D_new_merged_853
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_829 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_830, D, G, ) = kernel_06ece00a8b314a66aa8806a3fa109b25(S, G, D, _ok_829, _condition_830, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_829 = glam_release!(_ok_829, glam_args)
    if _condition_830[]
        _condition_830 = glam_release!(_condition_830, glam_args)
        _total_822 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_823 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_806 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_L_815 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        _G_H_818 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        _start_807 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
        _bucket_808 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _remaining_809 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _condition_828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_G_H_818, _G_L_815, _bucket_808, _condition_828, _delta_806, _start_807, D, ) = kernel_d5a2a165039d43a99fa4115ec864ba54(G, D, _total_822, _count_823, _delta_806, _G_L_815, _G_H_818, _start_807, _bucket_808, _remaining_809, _condition_828, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_823 = glam_release!(_count_823, glam_args)
        _remaining_809 = glam_release!(_remaining_809, glam_args)
        _total_822 = glam_release!(_total_822, glam_args)
        while _condition_828[]
            _condition_828 = glam_release!(_condition_828, glam_args)
            _lo_813 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _hi_814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _D_frontier_811 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
            _count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_frontier_811, _G_H_818, _G_L_815, _bucket_808, _condition_821, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_f387d3cc227842f5a7116375d16b01fa(_start_807, _bucket_808, _delta_806, D, _G_H_818, _G_L_815, _lo_813, _hi_814, _D_frontier_811, _count_810, _condition_821, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1))
            _count_810 = glam_release!(_count_810, glam_args)
            while _condition_821[]
                _condition_821 = glam_release!(_condition_821, glam_args)
                __D_frontier_811_prev_831 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), ))
                _D_reached_812 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), ))
                _count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_frontier_811_prev_831, _D_frontier_811 = _D_frontier_811, __D_frontier_811_prev_831
                (__D_frontier_811_prev_831, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_821, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_b0c0704d10104028bb904594a07865f4(_D_frontier_811, _G_L_815, _lo_813, _hi_814, D, _G_H_818, _bucket_808, _delta_806, _start_807, __D_frontier_811_prev_831, _D_reached_812, _count_810, _condition_821, finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), finch_size(_G_L_815, 1), finch_size(__D_frontier_811_prev_831, 0), finch_size(__D_frontier_811_prev_831, 1), finch_size(_D_reached_812, 0), finch_size(_D_reached_812, 1))
                _count_810 = glam_release!(_count_810, glam_args)
                __G_L_815_T_856 = glam_transpose(_G_L_815)
                __G_L_815_stored_857 = glam_stored(_G_L_815)
                while _condition_821[]
                    _condition_821 = glam_release!(_condition_821, glam_args)
                    _active_832 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_811_prev_831, 0), finch_size(__D_frontier_811_prev_831, 1), ))
                    _push_pull_cost_858 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_859 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_860 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_811_prev_831, __G_L_815_T_856, __G_L_815_stored_857, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_832, _bucket_808, _delta_806, _hi_814, _lo_813, _push_pull_condition_860, _start_807, D, ) = kernel_c153ab9a7b9c49ec99bf76e78be6780b(__D_frontier_811_prev_831, _D_frontier_811, __G_L_815_T_856, _G_L_815, __G_L_815_stored_857, _D_reached_812, _G_H_818, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _active_832, _push_pull_cost_858, _push_pull_cost_859, _push_pull_condition_860, finch_size(__D_frontier_811_prev_831, 0), finch_size(__D_frontier_811_prev_831, 1), finch_size(_active_832, 0), finch_size(_active_832, 1))
                    _push_pull_cost_858 = glam_release!(_push_pull_cost_858, glam_args)
                    _push_pull_cost_859 = glam_release!(_push_pull_cost_859, glam_args)
                    if _push_pull_condition_860[]
                        _push_pull_condition_860 = glam_release!(_push_pull_condition_860, glam_args)
                        _active_result_847 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_832, 0), finch_size(__G_L_815_T_856, 0), ))
                        _short_circuit_1134 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_811_prev_831, __G_L_815_T_856, __G_L_815_stored_857, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_result_847, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_b3694962dc714e9aa65638a5c2a2fda9(_active_832, __G_L_815_T_856, __D_frontier_811_prev_831, __G_L_815_stored_857, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _active_result_847, _short_circuit_1134, finch_size(_active_832, 0), finch_size(_active_832, 1), finch_size(__G_L_815_T_856, 0))
                        _active_832 = glam_release!(_active_832, glam_args)
                        _short_circuit_1134 = glam_release!(_short_circuit_1134, glam_args)
                    else
                        _push_pull_condition_860 = glam_release!(_push_pull_condition_860, glam_args)
                        _active_result_847 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_832, 0), finch_size(_G_L_815, 1), ))
                        (__D_frontier_811_prev_831, __G_L_815_T_856, __G_L_815_stored_857, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_result_847, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_953b804c993c4e5585f8bbd5540c6a98(_active_832, _G_L_815, __D_frontier_811_prev_831, __G_L_815_T_856, __G_L_815_stored_857, _D_frontier_811, _D_reached_812, _G_H_818, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _active_result_847, finch_size(_active_832, 0), finch_size(_active_832, 1), finch_size(_G_L_815, 1))
                        _active_832 = glam_release!(_active_832, glam_args)
                    end
                    __D_reached_812_new_845 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_847, 0), finch_size(_active_result_847, 1), ))
                    __D_reached_812_merged_846 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_847, 0), finch_size(_active_result_847, 1), ))
                    _count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_812, glam_args)
                    (__D_frontier_811_prev_831, __G_L_815_T_856, __G_L_815_stored_857, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_821, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_b2cd66b9763645c48179abb933f8fe08(_active_result_847, _D_frontier_811, _G_L_815, _D_reached_812, _lo_813, _hi_814, D, __D_frontier_811_prev_831, __G_L_815_T_856, __G_L_815_stored_857, _G_H_818, _bucket_808, _delta_806, _start_807, __D_reached_812_new_845, __D_reached_812_merged_846, _count_810, _condition_821, finch_size(_active_result_847, 0), finch_size(_active_result_847, 1), finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), finch_size(__D_reached_812_merged_846, 0), finch_size(__D_reached_812_merged_846, 1))
                    __D_reached_812_new_845 = glam_release!(__D_reached_812_new_845, glam_args)
                    _active_result_847 = glam_release!(_active_result_847, glam_args)
                    _count_810 = glam_release!(_count_810, glam_args)
                end
                _condition_821 = glam_release!(_condition_821, glam_args)
                break
            end
            _condition_821 = glam_release!(_condition_821, glam_args)
            _D_frontier_811 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
            _D_reached_812 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
            _remaining_809 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_frontier_811_prev_833, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_828, _delta_806, _start_807, D, ) = kernel_586d94335775481d9704db75b2247f71(D, _lo_813, _hi_814, _G_H_818, _bucket_808, _start_807, _delta_806, _G_L_815, _D_frontier_811, _D_reached_812, _remaining_809, _condition_828, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_818, 1), finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), finch_size(_D_reached_812, 0), finch_size(_D_reached_812, 1))
            _hi_814 = glam_release!(_hi_814, glam_args)
            _lo_813 = glam_release!(_lo_813, glam_args)
            _remaining_809 = glam_release!(_remaining_809, glam_args)
            __G_L_815_T_861 = glam_transpose(_G_L_815)
            __G_L_815_stored_862 = glam_stored(_G_L_815)
            __G_H_818_T_871 = glam_transpose(_G_H_818)
            __G_H_818_stored_872 = glam_stored(_G_H_818)
            while _condition_828[]
                _condition_828 = glam_release!(_condition_828, glam_args)
                _lo_813 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_811 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_821, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_14d3dc3a634447e2a458a62b933b0840(_start_807, _bucket_808, _delta_806, D, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_reached_812, _G_H_818, _G_L_815, _lo_813, _hi_814, _D_frontier_811, _count_810, _condition_821, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1))
                _count_810 = glam_release!(_count_810, glam_args)
                while _condition_821[]
                    _condition_821 = glam_release!(_condition_821, glam_args)
                    __D_frontier_811_prev_831 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), ))
                    _push_pull_cost_863 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_864 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_865 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _G_H_818, _G_L_815, _bucket_808, _delta_806, _hi_814, _lo_813, _push_pull_condition_865, _start_807, D, ) = kernel_1f23e3dd891d40a4b4f3b4fd5ce09605(_D_frontier_811, __G_L_815_T_861, _G_L_815, __G_L_815_stored_862, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, _G_H_818, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, __D_frontier_811_prev_831, _push_pull_cost_863, _push_pull_cost_864, _push_pull_condition_865, finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1))
                    _D_reached_812 = glam_release!(_D_reached_812, glam_args)
                    _push_pull_cost_863 = glam_release!(_push_pull_cost_863, glam_args)
                    _push_pull_cost_864 = glam_release!(_push_pull_cost_864, glam_args)
                    if _push_pull_condition_865[]
                        _push_pull_condition_865 = glam_release!(_push_pull_condition_865, glam_args)
                        _D_reached_812 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_811, 0), finch_size(__G_L_815_T_861, 0), ))
                        _short_circuit_1476 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_4c76f974e2804317bed314e93879f507(_D_frontier_811, __G_L_815_T_861, __D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_stored_862, _G_H_818, _G_L_815, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _D_reached_812, _short_circuit_1476, finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), finch_size(__G_L_815_T_861, 0))
                        _D_frontier_811 = glam_release!(_D_frontier_811, glam_args)
                        _short_circuit_1476 = glam_release!(_short_circuit_1476, glam_args)
                    else
                        _push_pull_condition_865 = glam_release!(_push_pull_condition_865, glam_args)
                        _D_reached_812 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_811, 0), finch_size(_G_L_815, 1), ))
                        (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_3d7b49d53f2f495e9ef7e7753e458a14(_D_frontier_811, _G_L_815, __D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _G_H_818, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _D_reached_812, finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), finch_size(_G_L_815, 1))
                        _D_frontier_811 = glam_release!(_D_frontier_811, glam_args)
                    end
                    _D_frontier_811 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_812, 0), finch_size(_D_reached_812, 1), ))
                    _count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_821, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_0ac0f94bb6554566a67f5aa8e8fc5df7(_D_reached_812, _lo_813, _hi_814, D, __D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _G_H_818, _G_L_815, _bucket_808, _delta_806, _start_807, _D_frontier_811, _count_810, _condition_821, finch_size(_D_reached_812, 0), finch_size(_D_reached_812, 1), finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1))
                    _count_810 = glam_release!(_count_810, glam_args)
                    while _condition_821[]
                        _condition_821 = glam_release!(_condition_821, glam_args)
                        _active_832 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_811_prev_831, 0), finch_size(__D_frontier_811_prev_831, 1), ))
                        _push_pull_cost_868 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _push_pull_cost_869 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_870 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_832, _bucket_808, _delta_806, _hi_814, _lo_813, _push_pull_condition_870, _start_807, D, ) = kernel_d4a01cdf1d0f4e14985862fd5a70975a(__D_frontier_811_prev_831, _D_frontier_811, __G_L_815_T_861, _G_L_815, __G_L_815_stored_862, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, _D_reached_812, _G_H_818, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _active_832, _push_pull_cost_868, _push_pull_cost_869, _push_pull_condition_870, finch_size(__D_frontier_811_prev_831, 0), finch_size(__D_frontier_811_prev_831, 1), finch_size(_active_832, 0), finch_size(_active_832, 1))
                        _push_pull_cost_868 = glam_release!(_push_pull_cost_868, glam_args)
                        _push_pull_cost_869 = glam_release!(_push_pull_cost_869, glam_args)
                        if _push_pull_condition_870[]
                            _push_pull_condition_870 = glam_release!(_push_pull_condition_870, glam_args)
                            _active_result_839 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_832, 0), finch_size(__G_L_815_T_861, 0), ))
                            _short_circuit_1709 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_result_839, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_517bfd7ed4c54db2b5b29610f28f2418(_active_832, __G_L_815_T_861, __D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _active_result_839, _short_circuit_1709, finch_size(_active_832, 0), finch_size(_active_832, 1), finch_size(__G_L_815_T_861, 0))
                            _active_832 = glam_release!(_active_832, glam_args)
                            _short_circuit_1709 = glam_release!(_short_circuit_1709, glam_args)
                        else
                            _push_pull_condition_870 = glam_release!(_push_pull_condition_870, glam_args)
                            _active_result_839 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_832, 0), finch_size(_G_L_815, 1), ))
                            (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_result_839, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_8abf58bd4abf4e04982162d4f7418ce0(_active_832, _G_L_815, __D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _bucket_808, _delta_806, _hi_814, _lo_813, _start_807, D, _active_result_839, finch_size(_active_832, 0), finch_size(_active_832, 1), finch_size(_G_L_815, 1))
                            _active_832 = glam_release!(_active_832, glam_args)
                        end
                        __D_reached_812_new_837 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_839, 0), finch_size(_active_result_839, 1), ))
                        __D_reached_812_merged_838 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_839, 0), finch_size(_active_result_839, 1), ))
                        _count_810 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_812, glam_args)
                        (__D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_821, _delta_806, _hi_814, _lo_813, _start_807, D, ) = kernel_17973b575e104356a5d9519db712fa9e(_active_result_839, _D_frontier_811, _G_L_815, _D_reached_812, _lo_813, _hi_814, D, __D_frontier_811_prev_831, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _G_H_818, _bucket_808, _delta_806, _start_807, __D_reached_812_new_837, __D_reached_812_merged_838, _count_810, _condition_821, finch_size(_active_result_839, 0), finch_size(_active_result_839, 1), finch_size(_D_frontier_811, 0), finch_size(_D_frontier_811, 1), finch_size(__D_reached_812_merged_838, 0), finch_size(__D_reached_812_merged_838, 1))
                        __D_reached_812_new_837 = glam_release!(__D_reached_812_new_837, glam_args)
                        _active_result_839 = glam_release!(_active_result_839, glam_args)
                        _count_810 = glam_release!(_count_810, glam_args)
                    end
                    _condition_821 = glam_release!(_condition_821, glam_args)
                    break
                end
                _condition_821 = glam_release!(_condition_821, glam_args)
                _D_frontier_811 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _active_834 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _push_pull_cost_873 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _push_pull_cost_874 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_875 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_834, _bucket_808, _delta_806, _push_pull_condition_875, _start_807, D, ) = kernel_41b28aabd6ff49c8a073d97866848d71(D, _lo_813, _hi_814, __D_frontier_811_prev_833, __G_H_818_T_871, _G_H_818, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_reached_812, _G_L_815, _bucket_808, _delta_806, _start_807, _D_frontier_811, _active_834, _push_pull_cost_873, _push_pull_cost_874, _push_pull_condition_875, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_811_prev_833, 0), finch_size(__D_frontier_811_prev_833, 1), finch_size(_active_834, 0), finch_size(_active_834, 1))
                _hi_814 = glam_release!(_hi_814, glam_args)
                _lo_813 = glam_release!(_lo_813, glam_args)
                _push_pull_cost_873 = glam_release!(_push_pull_cost_873, glam_args)
                _push_pull_cost_874 = glam_release!(_push_pull_cost_874, glam_args)
                if _push_pull_condition_875[]
                    _push_pull_condition_875 = glam_release!(_push_pull_condition_875, glam_args)
                    _active_result_844 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_834, 0), finch_size(__G_H_818_T_871, 0), ))
                    _short_circuit_1911 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_result_844, _bucket_808, _delta_806, _start_807, D, ) = kernel_57ce14d553204ac48bfcfee9f9e4b764(_active_834, __G_H_818_T_871, __D_frontier_811_prev_833, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _delta_806, _start_807, D, _active_result_844, _short_circuit_1911, finch_size(_active_834, 0), finch_size(_active_834, 1), finch_size(__G_H_818_T_871, 0))
                    _active_834 = glam_release!(_active_834, glam_args)
                    _short_circuit_1911 = glam_release!(_short_circuit_1911, glam_args)
                else
                    _push_pull_condition_875 = glam_release!(_push_pull_condition_875, glam_args)
                    _active_result_844 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_834, 0), finch_size(_G_H_818, 1), ))
                    (__D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_H_818, _G_L_815, _active_result_844, _bucket_808, _delta_806, _start_807, D, ) = kernel_2a018ef1cbf04f43bb61ed350c0a3a2f(_active_834, _G_H_818, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_frontier_811, _D_reached_812, _G_L_815, _bucket_808, _delta_806, _start_807, D, _active_result_844, finch_size(_active_834, 0), finch_size(_active_834, 1), finch_size(_G_H_818, 1))
                    _active_834 = glam_release!(_active_834, glam_args)
                end
                __D_reached_812_new_842 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_844, 0), finch_size(_active_result_844, 1), ))
                __D_reached_812_merged_843 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_result_844, 0), finch_size(_active_result_844, 1), ))
                _remaining_809 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_828 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(_D_reached_812, glam_args)
                (__D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _D_reached_812, _G_H_818, _G_L_815, _bucket_808, _condition_828, _delta_806, _start_807, D, ) = kernel_91312d4adf7a4e3eb4a321006702af25(_active_result_844, _D_frontier_811, _G_H_818, _D_reached_812, D, _bucket_808, _start_807, _delta_806, __D_frontier_811_prev_833, __G_H_818_T_871, __G_H_818_stored_872, __G_L_815_T_861, __G_L_815_stored_862, _G_L_815, __D_reached_812_new_842, __D_reached_812_merged_843, _remaining_809, _condition_828, finch_size(_active_result_844, 0), finch_size(_active_result_844, 1), finch_size(_D_frontier_811, 1), finch_size(D, 0), finch_size(D, 1), finch_size(__D_reached_812_merged_843, 0), finch_size(__D_reached_812_merged_843, 1))
                __D_reached_812_new_842 = glam_release!(__D_reached_812_new_842, glam_args)
                _D_frontier_811 = glam_release!(_D_frontier_811, glam_args)
                _active_result_844 = glam_release!(_active_result_844, glam_args)
                _remaining_809 = glam_release!(_remaining_809, glam_args)
            end
            _condition_828 = glam_release!(_condition_828, glam_args)
            break
        end
        _condition_828 = glam_release!(_condition_828, glam_args)
        _G_H_818 = glam_release!(_G_H_818, glam_args)
        _G_L_815 = glam_release!(_G_L_815, glam_args)
        _bucket_808 = glam_release!(_bucket_808, glam_args)
        _delta_806 = glam_release!(_delta_806, glam_args)
        _start_807 = glam_release!(_start_807, glam_args)
    else
        _condition_830 = glam_release!(_condition_830, glam_args)
        _init_arg_882 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_883 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_init_arg_882, _init_arg_883, D, G, ) = kernel_b7997cf6da3f4cb28ad0877753d96dbb(D, G, _init_arg_882, _init_arg_883)
        _init_arg_882 = glam_release!(_init_arg_882, glam_args)
        _init_arg_883 = glam_release!(_init_arg_883, glam_args)
        _changed_880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_880, D, G, ) = kernel_bf7fe5b6c0e14117bb208c340d7251f7(D, G, _changed_880)
        while _changed_880[]
            _changed_880 = glam_release!(_changed_880, glam_args)
            _D_prev_835 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_878 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _init_arg_879 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            (_D_prev_835, _init_arg_878, _init_arg_879, D, D_new, G, ) = kernel_357923ac52d64834bfe8327794f88512(D, G, _D_prev_835, D_new, _init_arg_878, _init_arg_879, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _init_arg_878 = glam_release!(_init_arg_878, glam_args)
            _init_arg_879 = glam_release!(_init_arg_879, glam_args)
            _changed_876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_835, _changed_876, D, D_new, G, ) = kernel_f844b85189d64856b857b94e02813d60(_D_prev_835, D, D_new, G, _changed_876)
            while _changed_876[]
                _changed_876 = glam_release!(_changed_876, glam_args)
                _D_prev_877 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _active_836 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_new_852 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_merged_853 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_835, _changed_876, D, D_new, G, ) = kernel_9150233fb46f40db882e71f9723a0c39(D, _D_prev_835, G, D_new, _D_prev_877, _active_836, _D_new_new_852, _D_new_merged_853, _changed_876, finch_size(D, 0), finch_size(D, 1), finch_size(_D_prev_835, 0), finch_size(_D_prev_835, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_836, 0), finch_size(_active_836, 1), finch_size(_D_new_merged_853, 0), finch_size(_D_new_merged_853, 1))
                _D_new_new_852 = glam_release!(_D_new_new_852, glam_args)
                _D_prev_877 = glam_release!(_D_prev_877, glam_args)
                _active_836 = glam_release!(_active_836, glam_args)
            end
            _changed_876 = glam_release!(_changed_876, glam_args)
            break
        end
        _changed_880 = glam_release!(_changed_880, glam_args)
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
