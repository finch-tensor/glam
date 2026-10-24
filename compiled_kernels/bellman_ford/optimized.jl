module Glam_bellman_ford_standard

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0000574b717f4d94948f3b2a286f92b6(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#3 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#3, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_982ac140fc1c48249e1aadc3541d3b77(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#5, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_421b1ece24304abbbaafab16bef8b77a(v0,v1,v2,v3,v4,v5,v6)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= false
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] < finch_size(v2,0))
        return v6,v0,v2,v3,v5,v1,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #condition#6, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_694cc20a213648db8f623d516a241801(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12,v14,v16)
        v6 .= Inf
        for v17 = 1:v14
            v6[v17] <<Finch.initwrite(Inf)>>= v5[v17]
        end
        v7 .= Inf
        for v18 = 1:v14
            if (v5[v18] != Inf)
                for v19 = 1:v12
                    v7[v19] <<min>>= (v5[v18] + v1[v19,v18])
                end
            end
        end
        v0 .= Inf
        for v20 = 1:v16
            v0[v20] <<Finch.initwrite(Inf)>>= v7[v20]
        end
        v2[] += 1
        v8 .= false
        for v21 = 1:v16
            v8[] |= (v7[v21] != v5[v21])
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v8[])
        return v7,v6,v9,v0,v1,v3,v8,v4,v2
    end
end)

# block kernel 4
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #condition#5, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_811396585831486a888b2393385ffdb4(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v8,v4,v1,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active#10, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e77358cc83094f769c21d5d95d87d88c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        for v22 = 1:v11
            v9[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        v10 .= Inf
        for v23 = 1:v12
            if !isequal(ifelse((v1[v23] != v0[v23]),0,Inf),Inf)
                v10[v23] <<Finch.initwrite(Inf)>>= ifelse((v1[v23] != v0[v23]),0,Inf)
            end
        end
        v1 .= Inf
        for v24 = 1:v11
            v1[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v2,v1,v3,v4,v10,v0,v9,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active#10, #push_pull_condition#20, D, D_old, G, P, source, t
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_6c3bda5d94b0433684832b507d6dc1d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        for v27 = 1:v16
            v12[] += ifelse((v0[v27] != Inf),v1[v27],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v12[] / max(min(v3[],finch_size(v4,0)),1)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v5,v6,v2,v1,v0,v15,v7,v8,v4,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#201 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active_result#11, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_a6fcbbf4469c42d4a1d6171fc4aa6686(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v25 = 1:v14
            v12 .= Inf
            for v26 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v26)] + v1[v26,v25])
            end
            if !isequal(v12[],Inf)
                v11[v25] <<min>>= v12[]
            end
        end
        return v2,v3,v1,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active_result#11, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ba61f68c742c4d168b92b2fd0fd31a59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v24 = 1:v12
            if (v0[v24] != Inf)
                for v25 = 1:v14
                    if !isequal((v0[v24] + v1[v25,v24]),Inf)
                        v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v11,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#11_stored#22 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active_result#11, #push_pull_condition#27, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_1f2a8ec13dc4452d9daa083b7bd340a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        for v27 = 1:v16
            v12[] += ifelse((v0[v27] != Inf),v1[v27],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(v2[],(v12[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v5,v6,v3,v1,v7,v15,v0,v8,v4,v9,v10,v11
    end
end)

# block kernel 10
# arguments: #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#324 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D#0_new#12, #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active_result#11, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_1fb043f05ced4e0ea817e207006d428d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
        return v11,v3,v4,v2,v5,v0,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D#0_new#12, #D#0, #D_prev#9, #G_T#14, #G_degree#17, #active_result#11, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_b592ae9f8c2d4f63aec1f8b7793c9a32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v13
            if (v1[v24] != Inf)
                for v25 = 1:v12
                    v11[v25] <<min>>= (ifelse((v0[Finch.follow(v25)] != Inf),0,Inf) + v1[v24] + v2[v25,v24])
                end
            end
        end
        return v11,v3,v4,v5,v6,v0,v7,v2,v8,v9,v10
    end
end)

# block kernel 12
# arguments: #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D#0_new#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_merged#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #condition#6, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_9a824f4cfe654899b20903d8ad74fd1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26)
        v11 .= Inf
        for v28 = 1:v15
            v11[v28] <<Finch.initwrite(Inf)>>= ifelse((v0[v28] != Inf),v1[v28],v2[v28])
        end
        v12 .= Inf
        for v29 = 1:v26
            v12[v29] <<Finch.initwrite(Inf)>>= v11[v29]
        end
        v3[] += 1
        v13 .= false
        for v30 = 1:v26
            v13[] |= (v11[v30] != v4[v30])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v11,v5,v6,v7,v14,v12,v8,v9,v13,v10,v3
    end
end)

# block kernel 13
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#17 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#17, #condition#5, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_64274f4644c44d5f9e8efafdf03c03c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v4,v5,v10,v6,v1,v7,v8,v9,v0
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_de424ad088a14e38b8e710b287128885(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 15
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8, D, G, source
# reuses kernel_982ac140fc1c48249e1aadc3541d3b77

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#498 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), Tuple{Float64, Int64}[]), 1))
        v6 = 1
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_95f17f11f73a47b1b939165bdab1fa52(v0,v1,v2,v3,v4,v5,v6,v8,v12)
        v5 .= (Inf, -1)
        for v13 = 1:v6
            for v14 = 1:v8
                v5[v14] <<Finch.minby>>= ((v0[v13] + ifelse(v1[v14,v13],Inf,v2[v14,v13])), (v13 - 1))
            end
        end
        v4 .= -1
        for v15 = 1:v12
            v4[v15] <<Finch.initwrite(-1)>>= last(v5[v15])
        end
        v4[identity(v3[] + 1)] := -1
        return v0,v4
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function bellman_ford_standard(G, source)
    local _init_arg_1, D, _init_arg_3, P, t, changed, _condition_5, D_old, _D_prev_9, _D_0, _condition_6, _G_T_14, _G_degree_17, _active_10, __active_10_stored_15, _push_pull_degree_sum_16, _push_pull_cost_18, _push_pull_cost_19, _push_pull_condition_20, _active_result_11, _short_circuit_201, __active_result_11_stored_22, _push_pull_degree_sum_23, _push_pull_cost_25, _push_pull_cost_26, _push_pull_condition_27, __D_0_new_12, _short_circuit_324, __D_0_merged_13, _init_arg_8, I, _P_argmin_498
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_0000574b717f4d94948f3b2a286f92b6(G, source, _init_arg_1)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, D, G, source, ) = kernel_982ac140fc1c48249e1aadc3541d3b77(G, D, source, _init_arg_3)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_5, D, G, P, changed, source, t, ) = kernel_421b1ece24304abbbaafab16bef8b77a(D, source, G, P, t, changed, _condition_5)
    while _condition_5[]
        _condition_5 = glam_release!(_condition_5, glam_args)
        D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_prev_9 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        D_old, D = D, D_old
        (_D_0, _D_prev_9, _condition_6, D, G, P, changed, source, t, ) = kernel_694cc20a213648db8f623d516a241801(D, G, t, P, source, D_old, _D_prev_9, _D_0, changed, _condition_6, finch_size(G, 1), finch_size(D_old, 0), finch_size(_D_0, 0))
        D_old = glam_release!(D_old, glam_args)
        if _condition_6[]
            _condition_6 = glam_release!(_condition_6, glam_args)
            break
        else
            _condition_6 = glam_release!(_condition_6, glam_args)
        end
        _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_0, _D_prev_9, _condition_5, D, G, P, changed, source, t, ) = kernel_811396585831486a888b2393385ffdb4(t, G, _D_0, _D_prev_9, D, P, changed, source, _condition_5)
        _G_T_14 = glam_transpose(G)
        _G_degree_17 = glam_out_degree(G)
        while _condition_5[]
            _condition_5 = glam_release!(_condition_5, glam_args)
            D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_10 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D, 0), ))
            (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_10, D, D_old, G, P, source, t, ) = kernel_e77358cc83094f769c21d5d95d87d88c(D, _D_prev_9, _D_0, _G_T_14, _G_degree_17, G, P, source, t, D_old, _active_10, finch_size(D, 0), finch_size(_D_prev_9, 0))
            changed = glam_release!(changed, glam_args)
            __active_10_stored_15 = glam_stored(_active_10)
            _push_pull_degree_sum_16 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_19 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_20 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_10, _push_pull_condition_20, D, D_old, G, P, source, t, ) = kernel_6c3bda5d94b0433684832b507d6dc1d4(_active_10, _G_degree_17, _G_T_14, __active_10_stored_15, G, _D_0, _D_prev_9, D, D_old, P, source, t, _push_pull_degree_sum_16, _push_pull_cost_18, _push_pull_cost_19, _push_pull_condition_20, finch_size(_active_10, 0))
            __active_10_stored_15 = glam_release!(__active_10_stored_15, glam_args)
            _push_pull_cost_18 = glam_release!(_push_pull_cost_18, glam_args)
            _push_pull_cost_19 = glam_release!(_push_pull_cost_19, glam_args)
            _push_pull_degree_sum_16 = glam_release!(_push_pull_degree_sum_16, glam_args)
            if _push_pull_condition_20[]
                _push_pull_condition_20 = glam_release!(_push_pull_condition_20, glam_args)
                _active_result_11 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_14, 0), ))
                _short_circuit_201 = Finch.ShortCircuitScalar{Inf, Float64}()
                (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_result_11, D, D_old, G, P, source, t, ) = kernel_a6fcbbf4469c42d4a1d6171fc4aa6686(_active_10, _G_T_14, _D_0, _D_prev_9, _G_degree_17, D, D_old, G, P, source, t, _active_result_11, _short_circuit_201, finch_size(_active_10, 0), finch_size(_G_T_14, 0))
                _active_10 = glam_release!(_active_10, glam_args)
                _short_circuit_201 = glam_release!(_short_circuit_201, glam_args)
            else
                _push_pull_condition_20 = glam_release!(_push_pull_condition_20, glam_args)
                _active_result_11 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
                (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_result_11, D, D_old, G, P, source, t, ) = kernel_ba61f68c742c4d168b92b2fd0fd31a59(_active_10, G, _D_0, _D_prev_9, _G_T_14, _G_degree_17, D, D_old, P, source, t, _active_result_11, finch_size(_active_10, 0), finch_size(G, 1))
                _active_10 = glam_release!(_active_10, glam_args)
            end
            __active_result_11_stored_22 = glam_stored(_active_result_11)
            _push_pull_degree_sum_23 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_26 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_27 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_result_11, _push_pull_condition_27, D, D_old, G, P, source, t, ) = kernel_1f2a8ec13dc4452d9daa083b7bd340a0(D, _G_degree_17, __active_result_11_stored_22, _G_T_14, G, _D_0, _D_prev_9, _active_result_11, D_old, P, source, t, _push_pull_degree_sum_23, _push_pull_cost_25, _push_pull_cost_26, _push_pull_condition_27, finch_size(D, 0))
            __active_result_11_stored_22 = glam_release!(__active_result_11_stored_22, glam_args)
            _push_pull_cost_25 = glam_release!(_push_pull_cost_25, glam_args)
            _push_pull_cost_26 = glam_release!(_push_pull_cost_26, glam_args)
            _push_pull_degree_sum_23 = glam_release!(_push_pull_degree_sum_23, glam_args)
            if _push_pull_condition_27[]
                _push_pull_condition_27 = glam_release!(_push_pull_condition_27, glam_args)
                __D_0_new_12 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
                _short_circuit_324 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__D_0_new_12, _D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_result_11, D_old, G, P, source, t, ) = kernel_1fb043f05ced4e0ea817e207006d428d(_active_result_11, D, _G_T_14, _D_0, _D_prev_9, _G_degree_17, D_old, G, P, source, t, __D_0_new_12, _short_circuit_324, finch_size(_active_result_11, 0), finch_size(D, 0))
                _short_circuit_324 = glam_release!(_short_circuit_324, glam_args)
                D = glam_release!(D, glam_args)
            else
                _push_pull_condition_27 = glam_release!(_push_pull_condition_27, glam_args)
                __D_0_new_12 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
                (__D_0_new_12, _D_0, _D_prev_9, _G_T_14, _G_degree_17, _active_result_11, D_old, G, P, source, t, ) = kernel_b592ae9f8c2d4f63aec1f8b7793c9a32(_active_result_11, D, G, _D_0, _D_prev_9, _G_T_14, _G_degree_17, D_old, P, source, t, __D_0_new_12, finch_size(_active_result_11, 0), finch_size(D, 0))
                D = glam_release!(D, glam_args)
            end
            __D_0_merged_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
            D = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_release!(_D_0, glam_args)
            (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _condition_6, D, G, P, changed, source, t, ) = kernel_9a824f4cfe654899b20903d8ad74fd1e(_active_result_11, __D_0_new_12, _D_0, t, D_old, _D_prev_9, _G_T_14, _G_degree_17, G, P, source, __D_0_merged_13, D, changed, _condition_6, finch_size(_active_result_11, 0), finch_size(__D_0_merged_13, 0))
            __D_0_new_12 = glam_release!(__D_0_new_12, glam_args)
            _active_result_11 = glam_release!(_active_result_11, glam_args)
            D_old = glam_release!(D_old, glam_args)
            if _condition_6[]
                _condition_6 = glam_release!(_condition_6, glam_args)
                break
            else
                _condition_6 = glam_release!(_condition_6, glam_args)
            end
            _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_9, _G_T_14, _G_degree_17, _condition_5, D, G, P, changed, source, t, ) = kernel_64274f4644c44d5f9e8efafdf03c03c6(t, G, _D_0, _D_prev_9, _G_T_14, _G_degree_17, D, P, changed, source, _condition_5)
        end
        _condition_5 = glam_release!(_condition_5, glam_args)
        break
    end
    _condition_5 = glam_release!(_condition_5, glam_args)
    t = glam_release!(t, glam_args)
    if changed[]
        changed = glam_release!(changed, glam_args)
        (D, P, ) = kernel_de424ad088a14e38b8e710b287128885(D, P, finch_size(D, 0))
        return (D, P, )
    else
        changed = glam_release!(changed, glam_args)
        P = glam_release!(P, glam_args)
    end
    _init_arg_8 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8, D, G, source, ) = kernel_982ac140fc1c48249e1aadc3541d3b77(G, D, source, _init_arg_8)
    I = glam_diagonal(_init_arg_8)
    _init_arg_8 = glam_release!(_init_arg_8, glam_args)
    P = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    _P_argmin_498 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(I, 1), ))
    (D, P, ) = kernel_95f17f11f73a47b1b939165bdab1fa52(D, I, G, source, P, _P_argmin_498, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_498, 0))
    _P_argmin_498 = glam_release!(_P_argmin_498, glam_args)
    I = glam_release!(I, glam_args)
    return (D, P, )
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
