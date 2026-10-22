module Glam_bellman_ford_standard

using Finch

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# Transposes the GLAM backend runs outside of Finch kernels.

using SparseArrays

# The transposes the caller provided for this call, each matrix keyed to its
# transpose and each transpose to its matrix. glam_call fills it around the
# driver.
const GLAM_TRANSPOSES = IdDict{Any, Any}()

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

# Free pools of tensors for the GLAM drivers to reuse. A driver acquires the
# tensors its kernels overwrite from the pool of their type, and releases the
# tensors nothing reads again to it. Only the types a driver acquires have a
# pool, and each pool keeps at most GLAM_POOL_CAPACITY tensors, dropping the
# oldest first.
const GLAM_POOL_CAPACITY = 16
const GLAM_POOLS = IdDict{Type, Vector}()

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

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    haskey(GLAM_TRANSPOSES, tns) || glam_release!(tns)
    return nothing
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#168 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#168, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0fc3a2a95a5647108895d31b4d921c69(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#171, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f0fc7baf468a4d54afcb9936dc54da1f(v0,v1,v2,v3,v4)
        v0[identity(v1[] + 1)] := 0.0
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= 0
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= (v3[] < (finch_size(v2,0) - 1))
        return v4,v0,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#167, #D_prev#173, #condition#172, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_7009c493a0884d19a1cfaaaab93f8b1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v13)
        v3 .= Inf
        for v14 = 1:v8
            v3[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        v4 .= Inf
        for v15 = 1:v8
            v4[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v5 .= Inf
        for v16 = 1:v8
            if (v0[v16] != Inf)
                for v17 = 1:v10
                    v5[v17] <<min>>= (v0[v16] + v1[v17,v16])
                end
            end
        end
        v0 .= Inf
        for v18 = 1:v13
            v0[v18] <<Finch.initwrite(Inf)>>= v5[v18]
        end
        v2[] += 1
        v6 .= false
        for v19 = 1:v13
            v6[] |= (v5[v19] != v3[v19])
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= !(v6[])
        return v5,v4,v7,v0,v1,v2
    end
end)

# block kernel 3
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#167, #D_prev#173, #condition#171, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dff97f3827144320aa3742966e67860c(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= (v0[] < (finch_size(v1,0) - 1))
        return v2,v3,v5,v4,v1,v0
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#174 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#180 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#182 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #active#174, #push_pull_condition#182, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_94a15b83471746c98a58d8d8608f0518(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v9 .= Inf
        for v25 = 1:v14
            v9[v25] <<Finch.initwrite(Inf)>>= v0[v25]
        end
        v10 .= Inf
        for v26 = 1:v15
            v10[v26] <<Finch.initwrite(Inf)>>= ifelse((v1[v26] != v0[v26]),0,Inf)
        end
        v1 .= Inf
        for v27 = 1:v14
            v1[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (min(finch_size(v10,0),finch_size(v3,0)) * (v4[] / max(finch_size(v3,0),1)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v5,v1,v2,v6,v4,v7,v10,v13,v0,v9,v3,v8
    end
end)

# block kernel 5
# arguments: #active#174 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#296 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #active_result#175, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b4912c7e195b4a5cae4b0dec0d9c0f7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v25 = 1:v14
            v12 .= Inf
            for v26 = 1:v13
                v12[] <<min>>= (v0[v26] + v1[v26,v25])
            end
            v11[v25] <<min>>= v12[]
        end
        return v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 6
# arguments: #active#174 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #active_result#175, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_9e547acebd1949b895a9cc6bf0dca4ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v24 = 1:v12
            if (v0[v24] != Inf)
                for v25 = 1:v14
                    v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v11,v8,v9,v1,v10
    end
end)

# block kernel 7
# arguments: #active_result#175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#185 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#186 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#187 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #active_result#175, #push_pull_condition#187, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e319347e6b464b4aa30321016cd940fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= min(finch_size(v0,0),finch_size(v1,0))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (min(finch_size(v2,0),finch_size(v3,0)) * min(finch_size(v0,0),(v4[] / max(finch_size(v3,0),1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v5,v6,v7,v1,v8,v4,v0,v13,v2,v9,v3,v10
    end
end)

# block kernel 8
# arguments: #active_result#175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#167_new#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#414 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D#167_new#176, #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #active_result#175, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_91804153d16745fb885ad0be635506e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v25 = 1:v13
            if (v0[v25] != Inf)
                v12 .= Inf
                for v26 = 1:v14
                    v12[] <<min>>= (ifelse((v0[v25] != Inf),0,Inf) + v1[v26] + v2[v26,v25])
                end
                v11[v25] <<min>>= v12[]
            end
        end
        return v11,v3,v4,v5,v2,v6,v7,v0,v8,v9,v10
    end
end)

# block kernel 9
# arguments: #active_result#175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#167_new#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D#167_new#176, #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #active_result#175, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_1a145ec4f7f54bb1a2488a525b0882ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v13
            if (v1[v24] != Inf)
                for v25 = 1:v12
                    v11[v25] <<min>>= (ifelse((v0[v25] != Inf),0,Inf) + v1[v24] + v2[v25,v24])
                end
            end
        end
        return v11,v3,v4,v5,v6,v7,v8,v0,v9,v2,v10
    end
end)

# block kernel 10
# arguments: #active_result#175 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D#167_new#176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D#167_merged#177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #condition#172, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_ad2816b481444ac589d324ddb2dfc4f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25)
        v11 .= Inf
        for v26 = 1:v14
            v11[v26] <<Finch.initwrite(Inf)>>= ifelse((v0[v26] != Inf),v1[v26],v2[v26])
        end
        v2 .= Inf
        for v27 = 1:v25
            v2[v27] <<Finch.initwrite(Inf)>>= v11[v27]
        end
        v3[] += 1
        v12 .= false
        for v28 = 1:v25
            v12[] |= (v11[v28] != v4[v28])
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v5,v6,v7,v8,v9,v13,v11,v10,v3
    end
end)

# block kernel 11
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#178 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#179 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#184 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#167, #D_prev#173, #G_T#178, #G_T#183, #G_stored#179, #G_stored#184, #condition#171, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_85375eda7e4646a4bba9b0e55bf3b395(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v0[] < (finch_size(v1,0) - 1))
        return v2,v3,v4,v5,v6,v7,v9,v8,v1,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))

function bellman_ford_standard(G, source)
    local _init_arg_168, D, t, _condition_171, D_old, _D_prev_173, _D_167, changed, _condition_172, glam_results, _G_T_178, _G_stored_179, _G_T_183, _G_stored_184, _active_174, _push_pull_cost_180, _push_pull_cost_181, _push_pull_condition_182, _active_result_175, _short_circuit_296, _push_pull_cost_185, _push_pull_cost_186, _push_pull_condition_187, __D_167_new_176, _short_circuit_414, __D_167_merged_177
    glam_args = (G, source, )
    _init_arg_168 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_168, G, source, ) = kernel_0fc3a2a95a5647108895d31b4d921c69(G, source, _init_arg_168)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_168[]))), Int(_init_arg_168[])))
    glam_release!(_init_arg_168)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_171 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_171, D, G, t, ) = kernel_f0fc7baf468a4d54afcb9936dc54da1f(D, source, G, t, _condition_171)
    while _condition_171[]
        glam_release!(_condition_171)
        D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_prev_173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_167 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_results = kernel_7009c493a0884d19a1cfaaaab93f8b1f(D, G, t, D_old, _D_prev_173, _D_167, changed, _condition_172, finch_size(D, 0), finch_size(G, 1), finch_size(_D_167, 0))
        glam_release!(D_old)
        glam_release!(changed)
        (_D_167, _D_prev_173, _condition_172, D, G, t, ) = glam_results
        if _condition_172[]
            glam_release!(_D_167)
            glam_release!(_D_prev_173)
            glam_release!(_condition_172)
            glam_release!(t)
            break
        else
            glam_release!(_condition_172)
        end
        _condition_171 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_167, _D_prev_173, _condition_171, D, G, t, ) = kernel_dff97f3827144320aa3742966e67860c(t, G, _D_167, _D_prev_173, D, _condition_171)
        _G_T_178 = glam_transpose(G)
        _G_stored_179 = glam_stored(G)
        _G_T_183 = glam_transpose(G)
        _G_stored_184 = glam_stored(G)
        while _condition_171[]
            glam_release!(_condition_171)
            D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_174 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _push_pull_cost_180 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_181 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_182 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_94a15b83471746c98a58d8d8608f0518(D, _D_prev_173, _G_T_178, G, _G_stored_179, _D_167, _G_T_183, _G_stored_184, t, D_old, _active_174, _push_pull_cost_180, _push_pull_cost_181, _push_pull_condition_182, finch_size(D, 0), finch_size(_D_prev_173, 0))
            glam_release!(_push_pull_cost_180)
            glam_release!(_push_pull_cost_181)
            (_D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _active_174, _push_pull_condition_182, D, D_old, G, t, ) = glam_results
            if _push_pull_condition_182[]
                glam_release!(_push_pull_condition_182)
                _active_result_175 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_178, 0), ))
                _short_circuit_296 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_b4912c7e195b4a5cae4b0dec0d9c0f7d(_active_174, _G_T_178, _D_167, _D_prev_173, _G_T_183, _G_stored_179, _G_stored_184, D, D_old, G, t, _active_result_175, _short_circuit_296, finch_size(_active_174, 0), finch_size(_G_T_178, 0))
                glam_release!(_active_174)
                glam_release!(_short_circuit_296)
                (_D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _active_result_175, D, D_old, G, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_182)
                _active_result_175 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                glam_results = kernel_9e547acebd1949b895a9cc6bf0dca4ea(_active_174, G, _D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, D, D_old, t, _active_result_175, finch_size(_active_174, 0), finch_size(G, 1))
                glam_release!(_active_174)
                (_D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _active_result_175, D, D_old, G, t, ) = glam_results
            end
            _push_pull_cost_185 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_186 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_187 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_e319347e6b464b4aa30321016cd940fa(_active_result_175, _G_T_183, D, G, _G_stored_184, _D_167, _D_prev_173, _G_T_178, _G_stored_179, D_old, t, _push_pull_cost_185, _push_pull_cost_186, _push_pull_condition_187)
            glam_release!(_push_pull_cost_185)
            glam_release!(_push_pull_cost_186)
            (_D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _active_result_175, _push_pull_condition_187, D, D_old, G, t, ) = glam_results
            if _push_pull_condition_187[]
                glam_release!(_push_pull_condition_187)
                __D_167_new_176 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_175, 0), ))
                _short_circuit_414 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_91804153d16745fb885ad0be635506e8(_active_result_175, D, _G_T_183, _D_167, _D_prev_173, _G_T_178, _G_stored_179, _G_stored_184, D_old, G, t, __D_167_new_176, _short_circuit_414, finch_size(_active_result_175, 0), finch_size(D, 0))
                glam_release!(_short_circuit_414)
                glam_release!(D)
                (__D_167_new_176, _D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _active_result_175, D_old, G, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_187)
                __D_167_new_176 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_175, 0), ))
                glam_results = kernel_1a145ec4f7f54bb1a2488a525b0882ac(_active_result_175, D, G, _D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, D_old, t, __D_167_new_176, finch_size(_active_result_175, 0), finch_size(D, 0))
                glam_release!(D)
                (__D_167_new_176, _D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _active_result_175, D_old, G, t, ) = glam_results
            end
            __D_167_merged_177 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_175, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_ad2816b481444ac589d324ddb2dfc4f2(_active_result_175, __D_167_new_176, _D_167, t, D_old, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, G, __D_167_merged_177, changed, _condition_172, finch_size(_active_result_175, 0), finch_size(__D_167_merged_177, 0))
            glam_release!(__D_167_new_176)
            glam_release!(_active_result_175)
            glam_release!(D_old)
            glam_release!(changed)
            (_D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _condition_172, D, G, t, ) = glam_results
            if _condition_172[]
                glam_release!(_D_167)
                glam_release!(_D_prev_173)
                glam_release!(_G_T_178, glam_args)
                glam_release!(_G_T_183, glam_args)
                glam_release!(_G_stored_179)
                glam_release!(_G_stored_184)
                glam_release!(_condition_172)
                glam_release!(t)
                break
            else
                glam_release!(_condition_172)
            end
            _condition_171 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, _condition_171, D, G, t, ) = kernel_85375eda7e4646a4bba9b0e55bf3b395(t, G, _D_167, _D_prev_173, _G_T_178, _G_T_183, _G_stored_179, _G_stored_184, D, _condition_171)
        end
        glam_release!(_D_167)
        glam_release!(_D_prev_173)
        glam_release!(_G_T_178, glam_args)
        glam_release!(_G_T_183, glam_args)
        glam_release!(_G_stored_179)
        glam_release!(_G_stored_184)
        glam_release!(_condition_171)
        glam_release!(t)
        break
    end
    glam_release!(_condition_171)
    glam_release!(t)
    return (D, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = bellman_ford_standard(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
