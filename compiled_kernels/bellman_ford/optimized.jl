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
    Finch.@finch_kernel function kernel_1efec555384d4df38915f5d96605dfc5(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_d121534f514a4b7aadd8a13bef864f43(v0,v1,v2,v3)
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
        v7 = 1
    Finch.@finch_kernel function kernel_fd0bc032aef74f22b0c31e8075e212af(v0,v1,v2,v3,v4,v5,v6,v7)
        v0 .= Inf
        for v11 = 1:v7
            v0[v11] <<Finch.initwrite(Inf)>>= Inf
        end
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
    Finch.@finch_kernel function kernel_5a037344abb448aab3dab63152768839(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12,v14,v16)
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
    Finch.@finch_kernel function kernel_eccb58cd3f994fb8a998772e2c887faa(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v8,v4,v1,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#10 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#18 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#16, #active#10, #push_pull_condition#19, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_29fe4b2af6094930836b48384568ab9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
        v9 .= Inf
        for v26 = 1:v15
            v9[v26] <<Finch.initwrite(Inf)>>= v0[v26]
        end
        v10 .= Inf
        for v27 = 1:v16
            v10[v27] <<Finch.initwrite(Inf)>>= ifelse((v1[v27] != v0[v27]),0,Inf)
        end
        v1 .= Inf
        for v28 = 1:v15
            v1[v28] <<Finch.initwrite(Inf)>>= v0[v28]
        end
        v11 .= 0.0
        for v29 = 1:v25
            v11[] += ifelse((v10[v29] != Inf),v2[v29],0.0)
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v3,0)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (min(finch_size(v10,0),finch_size(v4,0)) * (v11[] / max(min(finch_size(v10,0),finch_size(v4,0)),1)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v1,v3,v2,v10,v14,v0,v9,v4,v6,v7,v8
    end
end)

# block kernel 6
# arguments: #active#10 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#165 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#16, #active_result#11, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_db0b5d9497e84d99b58ac21e4202aa1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v25 = 1:v14
            v12 .= Inf
            for v26 = 1:v13
                v12[] <<min>>= (v0[v26] + v1[v26,v25])
            end
            v11[v25] <<min>>= v12[]
        end
        return v2,v3,v1,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: #active#10 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#16, #active_result#11, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c60aa3ea33d04eb6bdb1725acfdedb77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v24 = 1:v12
            if (v0[v24] != Inf)
                for v25 = 1:v14
                    v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                end
            end
        end
        return v2,v3,v4,v5,v11,v6,v7,v1,v8,v9,v10
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active_result#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#23 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#25 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#16, #active_result#11, #push_pull_condition#25, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_0fb9133a0141435691e24d3197f6db31(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        for v26 = 1:v15
            v11[] += ifelse((v0[v26] != Inf),v1[v26],0.0)
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= min(finch_size(v2,0),finch_size(v3,0))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(finch_size(v2,0),(v11[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v3,v1,v2,v14,v0,v7,v4,v8,v9,v10
    end
end)

# block kernel 9
# arguments: #active_result#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#286 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D#0_new#12, #D#0, #D_prev#9, #G_T#14, #G_degree#16, #active_result#11, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_012b758064094c92861cdb29a9b4c89f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

# block kernel 10
# arguments: #active_result#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D#0_new#12, #D#0, #D_prev#9, #G_T#14, #G_degree#16, #active_result#11, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_f2ac4327f63b4b1ea4fe3656706713f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v13
            if (v1[v24] != Inf)
                for v25 = 1:v12
                    v11[v25] <<min>>= (ifelse((v0[v25] != Inf),0,Inf) + v1[v24] + v2[v25,v24])
                end
            end
        end
        return v11,v3,v4,v5,v6,v0,v7,v2,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #active_result#11 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D#0_new#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_merged#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#16, #condition#6, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_d75252eef1094773abd728861111cb8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26)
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

# block kernel 12
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#14, #G_degree#16, #condition#5, D, G, P, changed, source, t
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
    Finch.@finch_kernel function kernel_df07d78135a24684a1414903e0a8d01a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v4,v5,v10,v6,v1,v7,v8,v9,v0
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_eed7724d3a4247bdbf566aaa88fbcc62(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 14
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8, D, G, source
# reuses kernel_d121534f514a4b7aadd8a13bef864f43

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#460 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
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
    Finch.@finch_kernel function kernel_eb474e5c7c9e47aaa232c5e793069494(v0,v1,v2,v3,v4,v5,v6,v8,v12)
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
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function bellman_ford_standard(G, source)
    local _init_arg_1, D, _init_arg_3, P, t, changed, _condition_5, D_old, _D_prev_9, _D_0, _condition_6, _G_T_14, _G_degree_16, _active_10, _push_pull_degree_sum_15, _push_pull_cost_17, _push_pull_cost_18, _push_pull_condition_19, _active_result_11, _short_circuit_165, _push_pull_degree_sum_21, _push_pull_cost_23, _push_pull_cost_24, _push_pull_condition_25, __D_0_new_12, _short_circuit_286, __D_0_merged_13, _init_arg_8, I, _P_argmin_460
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_1efec555384d4df38915f5d96605dfc5(G, source, _init_arg_1)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, D, G, source, ) = kernel_d121534f514a4b7aadd8a13bef864f43(G, D, source, _init_arg_3)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_5, D, G, P, changed, source, t, ) = kernel_fd0bc032aef74f22b0c31e8075e212af(D, source, G, P, t, changed, _condition_5, finch_size(D, 0))
    while _condition_5[]
        _condition_5 = glam_release!(_condition_5, glam_args)
        D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_prev_9 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        D_old, D = D, D_old
        (_D_0, _D_prev_9, _condition_6, D, G, P, changed, source, t, ) = kernel_5a037344abb448aab3dab63152768839(D, G, t, P, source, D_old, _D_prev_9, _D_0, changed, _condition_6, finch_size(G, 1), finch_size(D_old, 0), finch_size(_D_0, 0))
        D_old = glam_release!(D_old, glam_args)
        if _condition_6[]
            _condition_6 = glam_release!(_condition_6, glam_args)
            break
        else
            _condition_6 = glam_release!(_condition_6, glam_args)
        end
        _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_0, _D_prev_9, _condition_5, D, G, P, changed, source, t, ) = kernel_eccb58cd3f994fb8a998772e2c887faa(t, G, _D_0, _D_prev_9, D, P, changed, source, _condition_5)
        _G_T_14 = glam_transpose(G)
        _G_degree_16 = glam_out_degree(G)
        while _condition_5[]
            _condition_5 = glam_release!(_condition_5, glam_args)
            D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_10 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _push_pull_degree_sum_15 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_9, _G_T_14, _G_degree_16, _active_10, _push_pull_condition_19, D, D_old, G, P, source, t, ) = kernel_29fe4b2af6094930836b48384568ab9d(D, _D_prev_9, _G_degree_16, _G_T_14, G, _D_0, P, source, t, D_old, _active_10, _push_pull_degree_sum_15, _push_pull_cost_17, _push_pull_cost_18, _push_pull_condition_19, finch_size(D, 0), finch_size(_D_prev_9, 0), finch_size(_active_10, 0))
            _push_pull_cost_17 = glam_release!(_push_pull_cost_17, glam_args)
            _push_pull_cost_18 = glam_release!(_push_pull_cost_18, glam_args)
            _push_pull_degree_sum_15 = glam_release!(_push_pull_degree_sum_15, glam_args)
            changed = glam_release!(changed, glam_args)
            if _push_pull_condition_19[]
                _push_pull_condition_19 = glam_release!(_push_pull_condition_19, glam_args)
                _active_result_11 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_14, 0), ))
                _short_circuit_165 = Finch.ShortCircuitScalar{Inf, Float64}()
                (_D_0, _D_prev_9, _G_T_14, _G_degree_16, _active_result_11, D, D_old, G, P, source, t, ) = kernel_db0b5d9497e84d99b58ac21e4202aa1a(_active_10, _G_T_14, _D_0, _D_prev_9, _G_degree_16, D, D_old, G, P, source, t, _active_result_11, _short_circuit_165, finch_size(_active_10, 0), finch_size(_G_T_14, 0))
                _active_10 = glam_release!(_active_10, glam_args)
                _short_circuit_165 = glam_release!(_short_circuit_165, glam_args)
            else
                _push_pull_condition_19 = glam_release!(_push_pull_condition_19, glam_args)
                _active_result_11 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                (_D_0, _D_prev_9, _G_T_14, _G_degree_16, _active_result_11, D, D_old, G, P, source, t, ) = kernel_c60aa3ea33d04eb6bdb1725acfdedb77(_active_10, G, _D_0, _D_prev_9, _G_T_14, _G_degree_16, D, D_old, P, source, t, _active_result_11, finch_size(_active_10, 0), finch_size(G, 1))
                _active_10 = glam_release!(_active_10, glam_args)
            end
            _push_pull_degree_sum_21 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_23 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_24 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_25 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_9, _G_T_14, _G_degree_16, _active_result_11, _push_pull_condition_25, D, D_old, G, P, source, t, ) = kernel_0fb9133a0141435691e24d3197f6db31(D, _G_degree_16, _active_result_11, _G_T_14, G, _D_0, _D_prev_9, D_old, P, source, t, _push_pull_degree_sum_21, _push_pull_cost_23, _push_pull_cost_24, _push_pull_condition_25, finch_size(D, 0))
            _push_pull_cost_23 = glam_release!(_push_pull_cost_23, glam_args)
            _push_pull_cost_24 = glam_release!(_push_pull_cost_24, glam_args)
            _push_pull_degree_sum_21 = glam_release!(_push_pull_degree_sum_21, glam_args)
            if _push_pull_condition_25[]
                _push_pull_condition_25 = glam_release!(_push_pull_condition_25, glam_args)
                __D_0_new_12 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
                _short_circuit_286 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__D_0_new_12, _D_0, _D_prev_9, _G_T_14, _G_degree_16, _active_result_11, D_old, G, P, source, t, ) = kernel_012b758064094c92861cdb29a9b4c89f(_active_result_11, D, _G_T_14, _D_0, _D_prev_9, _G_degree_16, D_old, G, P, source, t, __D_0_new_12, _short_circuit_286, finch_size(_active_result_11, 0), finch_size(D, 0))
                _short_circuit_286 = glam_release!(_short_circuit_286, glam_args)
                D = glam_release!(D, glam_args)
            else
                _push_pull_condition_25 = glam_release!(_push_pull_condition_25, glam_args)
                __D_0_new_12 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
                (__D_0_new_12, _D_0, _D_prev_9, _G_T_14, _G_degree_16, _active_result_11, D_old, G, P, source, t, ) = kernel_f2ac4327f63b4b1ea4fe3656706713f4(_active_result_11, D, G, _D_0, _D_prev_9, _G_T_14, _G_degree_16, D_old, P, source, t, __D_0_new_12, finch_size(_active_result_11, 0), finch_size(D, 0))
                D = glam_release!(D, glam_args)
            end
            __D_0_merged_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
            D = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_release!(_D_0, glam_args)
            (_D_0, _D_prev_9, _G_T_14, _G_degree_16, _condition_6, D, G, P, changed, source, t, ) = kernel_d75252eef1094773abd728861111cb8f(_active_result_11, __D_0_new_12, _D_0, t, D_old, _D_prev_9, _G_T_14, _G_degree_16, G, P, source, __D_0_merged_13, D, changed, _condition_6, finch_size(_active_result_11, 0), finch_size(__D_0_merged_13, 0))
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
            (_D_0, _D_prev_9, _G_T_14, _G_degree_16, _condition_5, D, G, P, changed, source, t, ) = kernel_df07d78135a24684a1414903e0a8d01a(t, G, _D_0, _D_prev_9, _G_T_14, _G_degree_16, D, P, changed, source, _condition_5)
        end
        _condition_5 = glam_release!(_condition_5, glam_args)
        break
    end
    _condition_5 = glam_release!(_condition_5, glam_args)
    t = glam_release!(t, glam_args)
    if changed[]
        changed = glam_release!(changed, glam_args)
        (D, P, ) = kernel_eed7724d3a4247bdbf566aaa88fbcc62(D, P, finch_size(D, 0))
        return (D, P, )
    else
        changed = glam_release!(changed, glam_args)
        P = glam_release!(P, glam_args)
    end
    _init_arg_8 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8, D, G, source, ) = kernel_d121534f514a4b7aadd8a13bef864f43(G, D, source, _init_arg_8)
    I = glam_diagonal(_init_arg_8)
    _init_arg_8 = glam_release!(_init_arg_8, glam_args)
    P = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(I, 1), ))
    _P_argmin_460 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    (D, P, ) = kernel_eb474e5c7c9e47aaa232c5e793069494(D, I, G, source, P, _P_argmin_460, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_460, 0))
    _P_argmin_460 = glam_release!(_P_argmin_460, glam_args)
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
