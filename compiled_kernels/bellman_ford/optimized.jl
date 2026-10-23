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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_63c77aa8a157434d8edbf79ad7c25b43(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_1ff05195feee4b5598644d1b4737429d(v0,v1,v2,v3)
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
    Finch.@finch_kernel function kernel_3bae978b02d0431a923ae52964c4d530(v0,v1,v2,v3,v4,v5,v6)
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
        v10 = 1
        v12 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_79a98dfbeb7d44a2bea96b6653506ed1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v16)
        v5 .= Inf
        for v17 = 1:v10
            v5[v17] <<Finch.initwrite(Inf)>>= v0[v17]
        end
        v6 .= Inf
        for v18 = 1:v10
            v6[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v7 .= Inf
        for v19 = 1:v10
            if (v0[v19] != Inf)
                for v20 = 1:v12
                    v7[v20] <<min>>= (v0[v19] + v1[v20,v19])
                end
            end
        end
        v0 .= Inf
        for v21 = 1:v16
            v0[v21] <<Finch.initwrite(Inf)>>= v7[v21]
        end
        v2[] += 1
        v8 .= false
        for v22 = 1:v16
            v8[] |= (v7[v22] != v5[v22])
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
    Finch.@finch_kernel function kernel_107bcf5242f2444996ed7c4524c0bc38(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v8,v4,v1,v5,v6,v7,v0
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active#10, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_7336ba9cb3084f37bb1dca6ed9eadaf6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v27 = 1:v13
            v11[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        v12 .= Inf
        for v28 = 1:v14
            if !isequal(ifelse((v1[v28] != v0[v28]),0,Inf),Inf)
                v12[v28] <<Finch.initwrite(Inf)>>= ifelse((v1[v28] != v0[v28]),0,Inf)
            end
        end
        return v2,v1,v3,v4,v5,v6,v12,v0,v11,v7,v8,v9,v10
    end
end)

# block kernel 6
# arguments: ##active#10_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_stored#12 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #masked_copy#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active#10, #masked_copy#13, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_020aaab810344da19df7e2e3731b0c75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v0[] <= (0.02 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 7
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active#10, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
    Finch.@finch_kernel function kernel_447786a1a5f04d11ab9dec667925b449(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v27 = 1:v13
            if (v0[v27] != Inf)
                v2[v27] := v1[v27]
            end
        end
        return v3,v2,v4,v5,v6,v7,v0,v1,v8,v9,v10,v11,v12
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active#10, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_ae1a667d4e98470998097c8edc8416db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v27 = 1:v13
            v12[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v12,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11
    end
end)

# block kernel 9
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#10_stored#18 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#22 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active#10, #push_pull_condition#23, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
    Finch.@finch_kernel function kernel_ce27a87f2a884646852aea75f7b7e164(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= 0.0
        for v32 = 1:v18
            v14[] += ifelse((v0[v32] != Inf),v1[v32],0.0)
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v14[] / max(min(v3[],finch_size(v4,0)),1)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v5,v6,v2,v7,v1,v8,v0,v17,v9,v10,v4,v11,v12,v13
    end
end)

# block kernel 10
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#345 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active_result#14, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_1e5aea626adb452fb21b9b4c2e29c6f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v30 = 1:v16
            v14 .= Inf
            for v31 = 1:v15
                v14[] <<min>>= (v0[Finch.follow(v31)] + v1[v31,v30])
            end
            v13[v30] <<min>>= v14[]
        end
        return v2,v3,v1,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 11
# arguments: #active#10 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active_result#14, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_42792595e30b4df1b1b7d1a50e8a574f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= Inf
        for v29 = 1:v14
            if (v0[v29] != Inf)
                for v30 = 1:v16
                    v13[v30] <<min>>= (v0[v29] + v1[v30,v29])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v13,v8,v9,v1,v10,v11,v12
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active_result#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active_result#14, #push_pull_condition#29, D, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
    Finch.@finch_kernel function kernel_e3ad1fba1a7844b6889492d68cb52d4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= 0.0
        for v31 = 1:v17
            v13[] += ifelse((v0[v31] != Inf),v1[v31],0.0)
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= min(finch_size(v2,0),finch_size(v3,0))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(finch_size(v2,0),(v13[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v5,v6,v7,v3,v8,v1,v2,v16,v0,v9,v4,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active_result#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#487 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D#0_new#15, #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active_result#14, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8d0c79af78f146b89652f352b5a9bb82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v30 = 1:v15
            if (v0[v30] != Inf)
                v14 .= Inf
                for v31 = 1:v16
                    v14[] <<min>>= (ifelse((v0[v30] != Inf),0,Inf) + v1[v31] + v2[v31,v30])
                end
                v13[v30] <<min>>= v14[]
            end
        end
        return v13,v3,v4,v5,v2,v6,v7,v0,v8,v9,v10,v11,v12
    end
end)

# block kernel 14
# arguments: #active_result#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D#0_new#15, #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #active_result#14, D_old, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a4e5828dff8f44598b14b9eb80b8c9eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v29 = 1:v15
            if (v1[v29] != Inf)
                for v30 = 1:v14
                    v13[v30] <<min>>= (ifelse((v0[v30] != Inf),0,Inf) + v1[v29] + v2[v30,v29])
                end
            end
        end
        return v13,v3,v4,v5,v6,v7,v8,v0,v9,v2,v10,v11,v12
    end
end)

# block kernel 15
# arguments: #active_result#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D#0_new#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_merged#16 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #condition#6, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_748d7fb4a5f54327bbe184465e182c23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v30)
        v13 .= Inf
        for v31 = 1:v16
            v13[v31] <<Finch.initwrite(Inf)>>= ifelse((v0[v31] != Inf),v1[v31],v2[v31])
        end
        v2 .= Inf
        for v32 = 1:v30
            v2[v32] <<Finch.initwrite(Inf)>>= v13[v32]
        end
        v3[] += 1
        v14 .= false
        for v33 = 1:v30
            v14[] |= (v13[v33] != v4[v33])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v5,v6,v7,v8,v9,v15,v13,v10,v11,v14,v12,v3
    end
end)

# block kernel 16
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#17 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#24 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#20 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#26 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#9, #G_T#17, #G_T#24, #G_degree#20, #G_degree#26, #condition#5, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cc796331466546d0b1946fa2965a9a4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v4,v5,v6,v7,v12,v8,v1,v9,v10,v11,v0
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_a4ee76e8336842e495b609df86378131(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 18
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8, D, G, source
# reuses kernel_1ff05195feee4b5598644d1b4737429d

# block kernel 19
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#686 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_b2f19020631f41b7845b02c00191df5c(v0,v1,v2,v3,v4,v5,v6,v10)
        v5 .= Inf
        for v13 = 1:v6
            for v14 = 1:v10
                if !(v1[v14,v13])
                    v5[v14] <<min>>= (v0[v13] + v2[v14,v13])
                end
            end
        end
        v4 .= -1
        for v15 = 1:v6
            for v16 = 1:v10
                if Finch.and(Finch.and(!(v1[v16,v15]),isequal((v0[v15] + v2[v16,v15]),v5[v16])),!isequal(v5[v16],Inf))
                    v4[v16] := (v15 - 1)
                end
            end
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

function bellman_ford_standard(G, source)
    local _init_arg_1, D, _init_arg_3, P, t, changed, _condition_5, D_old, _D_prev_9, _D_0, _condition_6, glam_results, _G_T_17, _G_degree_20, _G_T_24, _G_degree_26, _active_10, __active_10_stored_11, _D_stored_12, _masked_copy_13, __active_10_stored_18, _push_pull_degree_sum_19, _push_pull_cost_21, _push_pull_cost_22, _push_pull_condition_23, _active_result_14, _short_circuit_345, _push_pull_degree_sum_25, _push_pull_cost_27, _push_pull_cost_28, _push_pull_condition_29, __D_0_new_15, _short_circuit_487, __D_0_merged_16, _init_arg_8, I, _P_argmin_686
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_63c77aa8a157434d8edbf79ad7c25b43(G, source, _init_arg_1)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    glam_release!(_init_arg_1)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, D, G, source, ) = kernel_1ff05195feee4b5598644d1b4737429d(G, D, source, _init_arg_3)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    glam_release!(_init_arg_3)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_5, D, G, P, changed, source, t, ) = kernel_3bae978b02d0431a923ae52964c4d530(D, source, G, P, t, changed, _condition_5)
    while true
        if _condition_5[]
        else
            glam_release!(_condition_5)
            glam_release!(t)
            break
        end
        @isdefined(changed) && glam_release!(changed)
        glam_release!(_condition_5)
        D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_prev_9 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_results = kernel_79a98dfbeb7d44a2bea96b6653506ed1(D, G, t, P, source, D_old, _D_prev_9, _D_0, changed, _condition_6, finch_size(D, 0), finch_size(G, 1), finch_size(_D_0, 0))
        glam_release!(D_old)
        (_D_0, _D_prev_9, _condition_6, D, G, P, changed, source, t, ) = glam_results
        if _condition_6[]
            glam_release!(_D_0)
            glam_release!(_D_prev_9)
            glam_release!(_condition_6)
            glam_release!(t)
            break
        else
            glam_release!(_condition_6)
        end
        _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_0, _D_prev_9, _condition_5, D, G, P, changed, source, t, ) = kernel_107bcf5242f2444996ed7c4524c0bc38(t, G, _D_0, _D_prev_9, D, P, changed, source, _condition_5)
        _G_T_17 = glam_transpose(G)
        _G_degree_20 = glam_out_degree(G)
        _G_T_24 = glam_transpose(G)
        _G_degree_26 = glam_out_degree(G)
        while true
            if _condition_5[]
            else
                glam_release!(_D_0)
                glam_release!(_D_prev_9)
                glam_release!(_G_T_17, glam_args)
                glam_release!(_G_T_24, glam_args)
                glam_release!(_G_degree_20)
                glam_release!(_G_degree_26)
                glam_release!(_condition_5)
                glam_release!(t)
                break
            end
            @isdefined(changed) && glam_release!(changed)
            glam_release!(_condition_5)
            D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_10 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D, 0), ))
            (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, D, D_old, G, P, source, t, ) = kernel_7336ba9cb3084f37bb1dca6ed9eadaf6(D, _D_prev_9, _D_0, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, G, P, source, t, D_old, _active_10, finch_size(D, 0), finch_size(_D_prev_9, 0))
            __active_10_stored_11 = glam_stored(_active_10)
            _D_stored_12 = glam_stored(D)
            _masked_copy_13 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_020aaab810344da19df7e2e3731b0c75(__active_10_stored_11, _D_stored_12, _D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, D, D_old, G, P, source, t, _masked_copy_13)
            glam_release!(__active_10_stored_11)
            glam_release!(_D_stored_12)
            (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, _masked_copy_13, D, D_old, G, P, source, t, ) = glam_results
            if _masked_copy_13[]
                glam_release!(_masked_copy_13)
                (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, D, D_old, G, P, source, t, ) = kernel_447786a1a5f04d11ab9dec667925b449(_active_10, D, _D_prev_9, _D_0, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, D_old, G, P, source, t, finch_size(_active_10, 0))
            else
                glam_release!(_D_prev_9)
                glam_release!(_masked_copy_13)
                _D_prev_9 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
                (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, D, D_old, G, P, source, t, ) = kernel_ae1a667d4e98470998097c8edc8416db(D, _D_0, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, D_old, G, P, source, t, _D_prev_9, finch_size(D, 0))
            end
            __active_10_stored_18 = glam_stored(_active_10)
            _push_pull_degree_sum_19 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_21 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_22 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_23 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_ce27a87f2a884646852aea75f7b7e164(_active_10, _G_degree_20, _G_T_17, __active_10_stored_18, G, _D_0, _D_prev_9, _G_T_24, _G_degree_26, D, D_old, P, source, t, _push_pull_degree_sum_19, _push_pull_cost_21, _push_pull_cost_22, _push_pull_condition_23, finch_size(_active_10, 0))
            glam_release!(__active_10_stored_18)
            glam_release!(_push_pull_cost_21)
            glam_release!(_push_pull_cost_22)
            glam_release!(_push_pull_degree_sum_19)
            (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_10, _push_pull_condition_23, D, D_old, G, P, source, t, ) = glam_results
            if _push_pull_condition_23[]
                glam_release!(_push_pull_condition_23)
                _active_result_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_17, 0), ))
                _short_circuit_345 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_1e5aea626adb452fb21b9b4c2e29c6f3(_active_10, _G_T_17, _D_0, _D_prev_9, _G_T_24, _G_degree_20, _G_degree_26, D, D_old, G, P, source, t, _active_result_14, _short_circuit_345, finch_size(_active_10, 0), finch_size(_G_T_17, 0))
                glam_release!(_active_10)
                glam_release!(_short_circuit_345)
                (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_result_14, D, D_old, G, P, source, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_23)
                _active_result_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                glam_results = kernel_42792595e30b4df1b1b7d1a50e8a574f(_active_10, G, _D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, D, D_old, P, source, t, _active_result_14, finch_size(_active_10, 0), finch_size(G, 1))
                glam_release!(_active_10)
                (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_result_14, D, D_old, G, P, source, t, ) = glam_results
            end
            _push_pull_degree_sum_25 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_27 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_28 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_29 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_e3ad1fba1a7844b6889492d68cb52d4e(D, _G_degree_26, _active_result_14, _G_T_24, G, _D_0, _D_prev_9, _G_T_17, _G_degree_20, D_old, P, source, t, _push_pull_degree_sum_25, _push_pull_cost_27, _push_pull_cost_28, _push_pull_condition_29, finch_size(D, 0))
            glam_release!(_push_pull_cost_27)
            glam_release!(_push_pull_cost_28)
            glam_release!(_push_pull_degree_sum_25)
            (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_result_14, _push_pull_condition_29, D, D_old, G, P, source, t, ) = glam_results
            if _push_pull_condition_29[]
                glam_release!(_push_pull_condition_29)
                __D_0_new_15 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_14, 0), ))
                _short_circuit_487 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_8d0c79af78f146b89652f352b5a9bb82(_active_result_14, D, _G_T_24, _D_0, _D_prev_9, _G_T_17, _G_degree_20, _G_degree_26, D_old, G, P, source, t, __D_0_new_15, _short_circuit_487, finch_size(_active_result_14, 0), finch_size(D, 0))
                glam_release!(_short_circuit_487)
                glam_release!(D)
                (__D_0_new_15, _D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_result_14, D_old, G, P, source, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_29)
                __D_0_new_15 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_14, 0), ))
                glam_results = kernel_a4e5828dff8f44598b14b9eb80b8c9eb(_active_result_14, D, G, _D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, D_old, P, source, t, __D_0_new_15, finch_size(_active_result_14, 0), finch_size(D, 0))
                glam_release!(D)
                (__D_0_new_15, _D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _active_result_14, D_old, G, P, source, t, ) = glam_results
            end
            __D_0_merged_16 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_14, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_748d7fb4a5f54327bbe184465e182c23(_active_result_14, __D_0_new_15, _D_0, t, D_old, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, G, P, source, __D_0_merged_16, changed, _condition_6, finch_size(_active_result_14, 0), finch_size(__D_0_merged_16, 0))
            glam_release!(__D_0_new_15)
            glam_release!(_active_result_14)
            glam_release!(D_old)
            (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _condition_6, D, G, P, changed, source, t, ) = glam_results
            if _condition_6[]
                glam_release!(_D_0)
                glam_release!(_D_prev_9)
                glam_release!(_G_T_17, glam_args)
                glam_release!(_G_T_24, glam_args)
                glam_release!(_G_degree_20)
                glam_release!(_G_degree_26)
                glam_release!(_condition_6)
                glam_release!(t)
                break
            else
                glam_release!(_condition_6)
            end
            _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, _condition_5, D, G, P, changed, source, t, ) = kernel_cc796331466546d0b1946fa2965a9a4e(t, G, _D_0, _D_prev_9, _G_T_17, _G_T_24, _G_degree_20, _G_degree_26, D, P, changed, source, _condition_5)
        end
        break
    end
    if changed[]
        glam_release!(changed)
        (D, P, ) = kernel_a4ee76e8336842e495b609df86378131(D, P, finch_size(D, 0))
        return (D, P, )
    else
        glam_release!(P)
        glam_release!(changed)
    end
    _init_arg_8 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8, D, G, source, ) = kernel_1ff05195feee4b5598644d1b4737429d(G, D, source, _init_arg_8)
    I = glam_diagonal(_init_arg_8)
    glam_release!(_init_arg_8)
    P = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    _P_argmin_686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(I, 1), ))
    glam_results = kernel_b2f19020631f41b7845b02c00191df5c(D, I, G, source, P, _P_argmin_686, finch_size(D, 0), finch_size(G, 1))
    glam_release!(_P_argmin_686)
    glam_release!(I)
    (D, P, ) = glam_results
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
