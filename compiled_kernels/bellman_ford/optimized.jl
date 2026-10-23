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
    Finch.@finch_kernel function kernel_6bac2b21862a4f2984e005914b9e6443(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_9a8754b39278497d94772cefad50d4b7(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#5, D, G, P, changed, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b3e8936de5b8483bbab35a00382ab5fa(v0,v1,v2,v3,v4,v5,v6)
        v0[identity(v1[] + 1)] := 0.0
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= false
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] < finch_size(v2,0))
        return v6,v0,v2,v3,v5,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#8, #condition#6, D, G, P, changed, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_664bb5e1fd114963a0713ba2180225f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11,v15)
        v4 .= Inf
        for v16 = 1:v9
            v4[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v5 .= Inf
        for v17 = 1:v9
            v5[v17] <<Finch.initwrite(Inf)>>= v0[v17]
        end
        v6 .= Inf
        for v18 = 1:v9
            if (v0[v18] != Inf)
                for v19 = 1:v11
                    v6[v19] <<min>>= (v0[v18] + v1[v19,v18])
                end
            end
        end
        v0 .= Inf
        for v20 = 1:v15
            v0[v20] <<Finch.initwrite(Inf)>>= v6[v20]
        end
        v2[] += 1
        v7 .= false
        for v21 = 1:v15
            v7[] |= (v6[v21] != v4[v21])
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v6,v5,v8,v0,v1,v3,v7,v2
    end
end)

# block kernel 4
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#8, #condition#5, D, G, P, changed, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4459244345fe48979c111422aedbda47(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v7,v4,v1,v5,v6,v0
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active#9, D, D_old, G, P, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_bad0034a666a4a409ec158e41574220a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= Inf
        for v21 = 1:v10
            v8[v21] <<Finch.initwrite(Inf)>>= v0[v21]
        end
        v9 .= Inf
        for v22 = 1:v11
            if !isequal(ifelse((v1[v22] != v0[v22]),0,Inf),Inf)
                v9[v22] <<Finch.initwrite(Inf)>>= ifelse((v1[v22] != v0[v22]),0,Inf)
            end
        end
        return v2,v1,v3,v4,v9,v0,v8,v5,v6,v7
    end
end)

# block kernel 6
# arguments: ##active#9_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #masked_copy#12 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#9_stored#10, #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active#9, #masked_copy#12, D, D_old, G, P, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_33ab17c903764cec8bf161eddc42b9ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] <= (0.02 * v1[]))
        return v0,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#9_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#9_stored#10, #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active#9, D, D_old, G, P, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_ccfc520e2de846cc808b5aaf189cb2a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v22 = 1:v11
            if (v0[v22] != Inf)
                v2[v22] := v1[v22]
            end
        end
        return v3,v4,v2,v5,v6,v0,v1,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#9_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0)), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#9_stored#10, #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active#9, D, D_old, G, P, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_93b24a19959d438fa1bbb182c112b2e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v22 = 1:v11
            v10[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v10,v3,v4,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#9_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#18 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active#9, #push_pull_condition#22, D, D_old, G, P, t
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
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_d21ad4d34d4640fc831930fc5573f931(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= 0.0
        for v26 = 1:v15
            v11[] += ifelse((v0[v26] != Inf),v1[v26],0.0)
        end
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v11[] / max(min(v3[],finch_size(v4,0)),1)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v2,v1,v0,v14,v7,v8,v4,v9,v10
    end
end)

# block kernel 10
# arguments: #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#299 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active_result#13, D, D_old, G, P, t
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.ShortCircuitScalar{Inf, Float64}()
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_93519981f7ab46cda4c9a84605e05f91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= Inf
        for v24 = 1:v13
            v11 .= Inf
            for v25 = 1:v12
                v11[] <<min>>= (v0[Finch.follow(v25)] + v1[v25,v24])
            end
            v10[v24] <<min>>= v11[]
        end
        return v2,v3,v1,v4,v10,v5,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: #active#9 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active_result#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active_result#13, D, D_old, G, P, t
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_5ab12ea5cfcf4812a6c420c1d63fd315(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= Inf
        for v23 = 1:v11
            if (v0[v23] != Inf)
                for v24 = 1:v13
                    v10[v24] <<min>>= (v0[v23] + v1[v24,v23])
                end
            end
        end
        return v2,v3,v4,v5,v10,v6,v7,v1,v8,v9
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #active_result#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active_result#13, #push_pull_condition#28, D, D_old, G, P, t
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_4725fb91b17347d7a3f8a3bb888ad290(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= 0.0
        for v25 = 1:v14
            v10[] += ifelse((v0[v25] != Inf),v1[v25],0.0)
        end
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= min(finch_size(v2,0),finch_size(v3,0))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v4,0)) * min(finch_size(v2,0),(v10[] / max(min(finch_size(v0,0),finch_size(v4,0)),1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v5,v6,v3,v1,v2,v13,v0,v7,v4,v8,v9
    end
end)

# block kernel 13
# arguments: #active_result#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#414 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D#0_new#14, #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active_result#13, D_old, G, P, t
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.ShortCircuitScalar{Inf, Float64}()
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_947c3fbde2a74b68a6fcee3684d26241(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= Inf
        for v24 = 1:v12
            if (v0[v24] != Inf)
                v11 .= Inf
                for v25 = 1:v13
                    v11[] <<min>>= (ifelse((v0[v24] != Inf),0,Inf) + v1[v25] + v2[v25,v24])
                end
                v10[v24] <<min>>= v11[]
            end
        end
        return v10,v3,v4,v2,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 14
# arguments: #active_result#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##D#0_new#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D#0_new#14, #D#0, #D_prev#8, #G_T#16, #G_degree#19, #active_result#13, D_old, G, P, t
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e144ad00fe1849eebaf27d8e528a0ef9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v12
            if (v1[v23] != Inf)
                for v24 = 1:v11
                    v10[v24] <<min>>= (ifelse((v0[v24] != Inf),0,Inf) + v1[v23] + v2[v24,v23])
                end
            end
        end
        return v10,v3,v4,v5,v6,v0,v7,v2,v8,v9
    end
end)

# block kernel 15
# arguments: #active_result#13 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D#0_new#14 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), ##D#0_merged#15 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#6 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #condition#6, D, G, P, changed, t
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_dc35f493c5da450bb63a994bdf212cfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v24)
        v10 .= Inf
        for v25 = 1:v13
            v10[v25] <<Finch.initwrite(Inf)>>= ifelse((v0[v25] != Inf),v1[v25],v2[v25])
        end
        v2 .= Inf
        for v26 = 1:v24
            v2[v26] <<Finch.initwrite(Inf)>>= v10[v26]
        end
        v3[] += 1
        v11 .= false
        for v27 = 1:v24
            v11[] |= (v10[v27] != v4[v27])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v5,v6,v7,v12,v10,v8,v9,v11,v3
    end
end)

# block kernel 16
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D#0 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#5 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D#0, #D_prev#8, #G_T#16, #G_degree#19, #condition#5, D, G, P, changed, t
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_43bc0d95c3404389ad52f5872006e98a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v0[] < finch_size(v1,0))
        return v2,v3,v4,v5,v9,v6,v1,v7,v8,v0
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_37c54a6cbb9d4d389a482c233f6fb18c(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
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

function bellman_ford_standard(G, source)
    local _init_arg_1, D, _init_arg_3, P, t, changed, _condition_5, D_old, _D_prev_8, _D_0, _condition_6, glam_results, _G_T_16, _G_degree_19, _active_9, __active_9_stored_10, _D_stored_11, _masked_copy_12, _push_pull_degree_sum_18, _push_pull_cost_20, _push_pull_cost_21, _push_pull_condition_22, _active_result_13, _short_circuit_299, _push_pull_degree_sum_24, _push_pull_cost_26, _push_pull_cost_27, _push_pull_condition_28, __D_0_new_14, _short_circuit_414, __D_0_merged_15
    glam_args = (G, source, )
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, G, source, ) = kernel_6bac2b21862a4f2984e005914b9e6443(G, source, _init_arg_1)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    glam_release!(_init_arg_1)
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, D, G, source, ) = kernel_9a8754b39278497d94772cefad50d4b7(G, D, source, _init_arg_3)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_3[]))), Int(_init_arg_3[])))
    glam_release!(_init_arg_3)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_5, D, G, P, changed, t, ) = kernel_b3e8936de5b8483bbab35a00382ab5fa(D, source, G, P, t, changed, _condition_5)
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
        _D_prev_8 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _D_0 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_results = kernel_664bb5e1fd114963a0713ba2180225f3(D, G, t, P, D_old, _D_prev_8, _D_0, changed, _condition_6, finch_size(D, 0), finch_size(G, 1), finch_size(_D_0, 0))
        glam_release!(D_old)
        (_D_0, _D_prev_8, _condition_6, D, G, P, changed, t, ) = glam_results
        if _condition_6[]
            glam_release!(_D_0)
            glam_release!(_D_prev_8)
            glam_release!(_condition_6)
            glam_release!(t)
            break
        else
            glam_release!(_condition_6)
        end
        _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_0, _D_prev_8, _condition_5, D, G, P, changed, t, ) = kernel_4459244345fe48979c111422aedbda47(t, G, _D_0, _D_prev_8, D, P, changed, _condition_5)
        _G_T_16 = glam_transpose(G)
        _G_degree_19 = glam_out_degree(G)
        while true
            if _condition_5[]
            else
                glam_release!(_D_0)
                glam_release!(_D_prev_8)
                glam_release!(_G_T_16, glam_args)
                glam_release!(_G_degree_19)
                glam_release!(_condition_5)
                glam_release!(t)
                break
            end
            @isdefined(changed) && glam_release!(changed)
            glam_release!(_condition_5)
            D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D, 0), ))
            (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_9, D, D_old, G, P, t, ) = kernel_bad0034a666a4a409ec158e41574220a(D, _D_prev_8, _D_0, _G_T_16, _G_degree_19, G, P, t, D_old, _active_9, finch_size(D, 0), finch_size(_D_prev_8, 0))
            __active_9_stored_10 = glam_stored(_active_9)
            _D_stored_11 = glam_stored(D)
            _masked_copy_12 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_33ab17c903764cec8bf161eddc42b9ce(__active_9_stored_10, _D_stored_11, _D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_9, D, D_old, G, P, t, _masked_copy_12)
            glam_release!(_D_stored_11)
            (__active_9_stored_10, _D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_9, _masked_copy_12, D, D_old, G, P, t, ) = glam_results
            if _masked_copy_12[]
                glam_release!(_masked_copy_12)
                (__active_9_stored_10, _D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_9, D, D_old, G, P, t, ) = kernel_ccfc520e2de846cc808b5aaf189cb2a5(_active_9, D, _D_prev_8, __active_9_stored_10, _D_0, _G_T_16, _G_degree_19, D_old, G, P, t, finch_size(_active_9, 0))
            else
                glam_release!(_D_prev_8)
                glam_release!(_masked_copy_12)
                _D_prev_8 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
                (__active_9_stored_10, _D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_9, D, D_old, G, P, t, ) = kernel_93b24a19959d438fa1bbb182c112b2e8(D, __active_9_stored_10, _D_0, _G_T_16, _G_degree_19, _active_9, D_old, G, P, t, _D_prev_8, finch_size(D, 0))
            end
            _push_pull_degree_sum_18 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_20 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_21 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_22 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_d21ad4d34d4640fc831930fc5573f931(_active_9, _G_degree_19, _G_T_16, __active_9_stored_10, G, _D_0, _D_prev_8, D, D_old, P, t, _push_pull_degree_sum_18, _push_pull_cost_20, _push_pull_cost_21, _push_pull_condition_22, finch_size(_active_9, 0))
            glam_release!(__active_9_stored_10)
            glam_release!(_push_pull_cost_20)
            glam_release!(_push_pull_cost_21)
            glam_release!(_push_pull_degree_sum_18)
            (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_9, _push_pull_condition_22, D, D_old, G, P, t, ) = glam_results
            if _push_pull_condition_22[]
                glam_release!(_push_pull_condition_22)
                _active_result_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_16, 0), ))
                _short_circuit_299 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_93519981f7ab46cda4c9a84605e05f91(_active_9, _G_T_16, _D_0, _D_prev_8, _G_degree_19, D, D_old, G, P, t, _active_result_13, _short_circuit_299, finch_size(_active_9, 0), finch_size(_G_T_16, 0))
                glam_release!(_active_9)
                glam_release!(_short_circuit_299)
                (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_result_13, D, D_old, G, P, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_22)
                _active_result_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                glam_results = kernel_5ab12ea5cfcf4812a6c420c1d63fd315(_active_9, G, _D_0, _D_prev_8, _G_T_16, _G_degree_19, D, D_old, P, t, _active_result_13, finch_size(_active_9, 0), finch_size(G, 1))
                glam_release!(_active_9)
                (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_result_13, D, D_old, G, P, t, ) = glam_results
            end
            _push_pull_degree_sum_24 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _push_pull_cost_27 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_28 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_4725fb91b17347d7a3f8a3bb888ad290(D, _G_degree_19, _active_result_13, _G_T_16, G, _D_0, _D_prev_8, D_old, P, t, _push_pull_degree_sum_24, _push_pull_cost_26, _push_pull_cost_27, _push_pull_condition_28, finch_size(D, 0))
            glam_release!(_push_pull_cost_26)
            glam_release!(_push_pull_cost_27)
            glam_release!(_push_pull_degree_sum_24)
            (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_result_13, _push_pull_condition_28, D, D_old, G, P, t, ) = glam_results
            if _push_pull_condition_28[]
                glam_release!(_push_pull_condition_28)
                __D_0_new_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_13, 0), ))
                _short_circuit_414 = Finch.ShortCircuitScalar{Inf, Float64}()
                glam_results = kernel_947c3fbde2a74b68a6fcee3684d26241(_active_result_13, D, _G_T_16, _D_0, _D_prev_8, _G_degree_19, D_old, G, P, t, __D_0_new_14, _short_circuit_414, finch_size(_active_result_13, 0), finch_size(D, 0))
                glam_release!(_short_circuit_414)
                glam_release!(D)
                (__D_0_new_14, _D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_result_13, D_old, G, P, t, ) = glam_results
            else
                glam_release!(_push_pull_condition_28)
                __D_0_new_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_13, 0), ))
                glam_results = kernel_e144ad00fe1849eebaf27d8e528a0ef9(_active_result_13, D, G, _D_0, _D_prev_8, _G_T_16, _G_degree_19, D_old, P, t, __D_0_new_14, finch_size(_active_result_13, 0), finch_size(D, 0))
                glam_release!(D)
                (__D_0_new_14, _D_0, _D_prev_8, _G_T_16, _G_degree_19, _active_result_13, D_old, G, P, t, ) = glam_results
            end
            __D_0_merged_15 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_13, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_6 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_results = kernel_dc35f493c5da450bb63a994bdf212cfc(_active_result_13, __D_0_new_14, _D_0, t, D_old, _D_prev_8, _G_T_16, _G_degree_19, G, P, __D_0_merged_15, changed, _condition_6, finch_size(_active_result_13, 0), finch_size(__D_0_merged_15, 0))
            glam_release!(__D_0_new_14)
            glam_release!(_active_result_13)
            glam_release!(D_old)
            (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _condition_6, D, G, P, changed, t, ) = glam_results
            if _condition_6[]
                glam_release!(_D_0)
                glam_release!(_D_prev_8)
                glam_release!(_G_T_16, glam_args)
                glam_release!(_G_degree_19)
                glam_release!(_condition_6)
                glam_release!(t)
                break
            else
                glam_release!(_condition_6)
            end
            _condition_5 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_0, _D_prev_8, _G_T_16, _G_degree_19, _condition_5, D, G, P, changed, t, ) = kernel_43bc0d95c3404389ad52f5872006e98a(t, G, _D_0, _D_prev_8, _G_T_16, _G_degree_19, D, P, changed, _condition_5)
        end
        break
    end
    if changed[]
        glam_release!(changed)
        (D, P, ) = kernel_37c54a6cbb9d4d389a482c233f6fb18c(D, P, finch_size(D, 0))
        return (D, P, )
    else
        glam_release!(changed)
    end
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
