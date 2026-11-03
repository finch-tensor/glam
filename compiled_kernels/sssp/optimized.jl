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
    Finch.@finch_kernel function kernel_6aa39fa541ab40b7b46923365c1d606f(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#32 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#33 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#33, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_f19f120bfb904fbba80b318ad70d1f4b(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#6 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#7 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#31 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#31, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_58518cda0edb43b4bdf977cf52152612(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v2 .= 0.0
        for v11 = 1:v8
            for v12 = 1:v9
                v2[] += ifelse(!isequal(v0[v12,v11],Inf),abs(v0[v12,v11]),0.0)
            end
        end
        v3 .= 0
        for v13 = 1:v8
            for v14 = 1:v9
                v3[] += !isequal(v0[v14,v13],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v15 = 1:v10
            v5[] <<min>>= v1[v15]
        end
        v6 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v6[] &= Finch.or(isequal(v0[v17,v16],Inf),!((v4[] <= v0[v17,v16])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 3
# arguments: #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2ad1984fd54411085fcf4db797abfcf(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#4, #G_T#61, #G_degree#64, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8b426c08c89540a3a1afc9bdc3a51bcc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v18)
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v9 .= Inf
        for v19 = 1:v12
            if !isequal(ifelse(Finch.and((v3[v19] >= v7[]),(v3[v19] < v8[])),v3[v19],Inf),Inf)
                v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v19] >= v7[]),(v3[v19] < v8[])),v3[v19],Inf)
            end
        end
        v10 .= 0
        for v20 = 1:v18
            v10[] += !isequal(v9[v20],Inf)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v9,v4,v5,v1,v11,v2,v8,v7,v0,v3,v6
    end
end)

# block kernel 5
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #G_T#61, #G_degree#64, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_82029363772b452d94c22691bbc41ebb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v19 = 1:v11
            if !isequal(v0[v19],Inf)
                v10[v19] <<Finch.initwrite(Inf)>>= v0[v19]
            end
        end
        return v10,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 6
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#62 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#63 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#65 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#66 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#67 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #G_T#61, #G_degree#64, #bucket#17, #delta#2, #hi#21, #lo#20, #push_pull_condition#67, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_711f4e12c8644b6ea618dd82f85b4e8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        for v24 = 1:v16
            v12[] += ifelse(!isequal(v0[v24],Inf),v1[v24],0.0)
        end
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v12[] / max(min(v3[],finch_size(v4,0)),1)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v5,v0,v2,v1,v6,v7,v8,v9,v15,v10,v11,v4
    end
end)

# block kernel 7
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#382 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#34, #D_reached#5, #G_T#61, #G_degree#64, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_f83ffa27901347cc9404c9da7e977281(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v22 = 1:v14
            v12 .= Inf
            for v23 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v23)] + v1[v23,v22])
            end
            if !isequal(v12[],Inf)
                v11[v22] <<min>>= v12[]
            end
        end
        return v2,v11,v1,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, #D_reached#5, #G_T#61, #G_degree#64, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_92a65e534bfe42179be8e17e04dbbe32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(v0[v21],Inf)
                for v22 = 1:v14
                    if !isequal((v0[v21] + v1[v22,v21]),Inf)
                        v11[v22] <<min>>= (v0[v21] + v1[v22,v21])
                    end
                end
            end
        end
        return v2,v11,v3,v4,v5,v6,v7,v8,v9,v10,v1
    end
end)

# block kernel 9
# arguments: #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_82613c4f678f41dcae502b7ebab08c91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v22)
        v11 .= Inf
        for v23 = 1:v14
            if !isequal(ifelse(Finch.and(Finch.and((v0[v23] >= v1[]),(v0[v23] < v2[])),!isequal(min(v0[v23],v3[v23]),v3[v23])),v0[v23],Inf),Inf)
                v11[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v23] >= v1[]),(v0[v23] < v2[])),!isequal(min(v0[v23],v3[v23]),v3[v23])),v0[v23],Inf)
            end
        end
        for v24 = 1:v14
            v3[v24] <<min>>= v0[v24]
        end
        v12 .= 0
        for v25 = 1:v22
            v12[] += !isequal(v11[v25],Inf)
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v11,v0,v5,v6,v7,v13,v8,v2,v1,v9,v3,v10
    end
end)

# block kernel 10
# arguments: ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #active#35, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_7a7b8288566b47f28b3a5f9be802948a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v22)
        v12 .= Inf
        for v23 = 1:v13
            if !isequal(ifelse(!isequal(v0[v23],v1[v23]),0,Inf),Inf)
                v12[v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v23],v1[v23]),0,Inf)
            end
        end
        for v24 = 1:v22
            if !isequal(v12[v24],Inf)
                v0[v24] := v1[v24]
            end
        end
        return v0,v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#35_stored#69 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#72 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#74 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #active#35, #bucket#17, #delta#2, #hi#21, #lo#20, #push_pull_condition#74, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
    Finch.@finch_kernel function kernel_e6afda1a114245448bfb896610793d7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= 0.0
        for v28 = 1:v18
            v14[] += ifelse(!isequal(v0[v28],Inf),v1[v28],0.0)
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (min(v3[],finch_size(v4,0)) * (v14[] / max(min(v3[],finch_size(v4,0)),1)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v5,v6,v7,v2,v1,v0,v8,v9,v10,v11,v17,v12,v13,v4
    end
end)

# block kernel 12
# arguments: #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#580 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #active_result#44, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9719c940f1584d8db558f0da8c864608(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v26 = 1:v16
            v14 .= Inf
            for v27 = 1:v15
                v14[] <<min>>= (v0[Finch.follow(v27)] + v1[v27,v26])
            end
            if !isequal(v14[],Inf)
                v13[v26] <<min>>= v14[]
            end
        end
        return v2,v3,v4,v1,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active#35 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #active_result#44, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_e08bceb03e3645dbbfccac7ade3f677b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v16
                    if !isequal((v0[v25] + v1[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v1[v26,v25])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 14
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#44_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#77 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#78 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#80 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#81 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#82 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #active_result#44, #bucket#17, #delta#2, #hi#21, #lo#20, #push_pull_condition#82, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_8d0205eb19dd4c61aac0d4f39cc15f98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= 0.0
        for v29 = 1:v19
            v15[] += ifelse(!isequal(v0[v29],Inf),v1[v29],0.0)
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= min(v2[],finch_size(v3,0))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min(v2[],(v15[] / max(min(v4[],finch_size(v5,0)),1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v6,v0,v7,v3,v1,v8,v9,v10,v11,v12,v18,v13,v14,v5
    end
end)

# block kernel 15
# arguments: #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#5_new#42 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#714 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#34, ##D_reached#5_new#42, #D_reached#5, #G_T#61, #G_degree#64, #active_result#44, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_fb5950d2273f46b488662e7bc05ba7a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v26 = 1:v15
            if !isequal(v0[v26],Inf)
                v14 .= Inf
                for v27 = 1:v16
                    v14[] <<min>>= (ifelse(!isequal(v0[v26],Inf),0,Inf) + v1[Finch.follow(v27)] + v2[v27,v26])
                end
                if !isequal(v14[],Inf)
                    v13[v26] <<min>>= v14[]
                end
            end
        end
        return v3,v13,v4,v2,v5,v0,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 16
# arguments: #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#42 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#34, ##D_reached#5_new#42, #D_reached#5, #G_T#61, #G_degree#64, #active_result#44, #bucket#17, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_7b0e7f4a0df04694a468503669862b17(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v25 = 1:v15
            if !isequal(v1[v25],Inf)
                for v26 = 1:v14
                    if !isequal((ifelse(!isequal(v0[Finch.follow(v26)],Inf),0,Inf) + v1[v25] + v2[v26,v25]),Inf)
                        v13[v26] <<min>>= (ifelse(!isequal(v0[Finch.follow(v26)],Inf),0,Inf) + v1[v25] + v2[v26,v25])
                    end
                end
            end
        end
        return v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v2
    end
end)

# block kernel 17
# arguments: #active_result#44 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#42 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#34 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#5_merged#43 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#34, #D_frontier#4, #D_reached#5, #G_T#61, #G_degree#64, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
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
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_cee79899362d4e96a39b46f252a7199f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v27,v28)
        v13 .= Inf
        for v29 = 1:v17
            if !isequal(ifelse(!isequal(v0[v29],Inf),v1[v29],v2[v29]),Inf)
                v13[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],Inf),v1[v29],v2[v29])
            end
        end
        v14 .= Inf
        for v30 = 1:v27
            if !isequal(ifelse(Finch.and(Finch.and((v13[v30] >= v3[]),(v13[v30] < v4[])),!isequal(min(v13[v30],v5[v30]),v5[v30])),v13[v30],Inf),Inf)
                v14[v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v13[v30] >= v3[]),(v13[v30] < v4[])),!isequal(min(v13[v30],v5[v30]),v5[v30])),v13[v30],Inf)
            end
        end
        for v31 = 1:v27
            v5[v31] <<min>>= v13[v31]
        end
        v15 .= 0
        for v32 = 1:v28
            v15[] += !isequal(v14[v32],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v6,v14,v13,v7,v8,v9,v16,v10,v4,v3,v11,v5,v12
    end
end)

# block kernel 18
# arguments: #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#61 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#64 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#61, #G_degree#64, #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
    Finch.@finch_kernel function kernel_d19d2cdf9290417ea12a7675d5bdc3b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v0[] += 1
        v7 .= 0
        for v15 = 1:v9
            v7[] += Finch.and((v1[v15] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15],Inf))
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v4,v5,v0,v8,v3,v2,v1,v6
    end
end)

# block kernel 19
# arguments: #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_ff50886d79fd49f9b59b1a42f253638a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v16 = 1:v9
            for v17 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf),Inf)
                    v4[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf)
                end
            end
        end
        v5 .= Inf
        for v18 = 1:v9
            for v19 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 0
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 20
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_1d970c32636d4f838131babd6ad95f6b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 21
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_03d2f396b93e4a719378ab7ffff47120(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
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

# block kernel 22
# arguments: ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#83, ##G_L#10_degree#86, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active#37, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_289614dfa3ca4d88bfcd75d00e35c69c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25)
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

# block kernel 23
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37_stored#84 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#85 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#87 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#89 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#83, ##G_L#10_degree#86, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active#37, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#89, #start#3, D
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
    Finch.@finch_kernel function kernel_616060856b3940b396fa45c1ae450a13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 24
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1047 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#83, ##G_L#10_degree#86, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_cea676e044c54b11a9f5af5e2b9e2820(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 25
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#83, ##G_L#10_degree#86, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_0e3f18676e6748c99747010c32c6a69f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 26
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#55_stored#91 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#92 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#95 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#97 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#83, ##G_L#10_degree#86, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#97, #start#3, D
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
    Finch.@finch_kernel function kernel_d28c76a2758542409d705af3b57d2fe7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 27
# arguments: #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1193 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#36, ##D_reached#5_new#53, ##G_L#10_T#83, ##G_L#10_degree#86, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_15c6f7c0ecc4412892af26f14fa185be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 28
# arguments: #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##D_reached#5_new#53, ##G_L#10_T#83, ##G_L#10_degree#86, #D_reached#5, #G_H#13, #G_L#10, #active_result#55, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_71014d742c0b45ba9c71055eb09e5732(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 29
# arguments: #active_result#55 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#53 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#83 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#86 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#5_merged#54 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##G_L#10_T#83, ##G_L#10_degree#86, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_86b1bd7624174037b6498b4952d7ab06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v31)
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

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#38, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_7a7e2f8106624018a9896f214f1984df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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

# block kernel 31
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_c5e4c5bc400b41a2a5a9f4147a6bfa1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30)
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

# block kernel 32
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_255c2bbb5ed94d12962e1c4075f17ab0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v29 = 1:v15
            if !isequal(v0[v29],Inf)
                v14[v29] <<Finch.initwrite(Inf)>>= v0[v29]
            end
        end
        return v14,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 33
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#99 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#102 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#104, #start#3, D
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
    Finch.@finch_kernel function kernel_fdcf5b578e734756b0a563c5ff0f97eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 34
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1540 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_24aac90e0da24d7abeb90936047d49cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 35
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_cdb2782d6bea429bb3ee88ccb80295f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

# block kernel 36
# arguments: #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_ecb0a9083f704b4391fa496bf4cac26c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32)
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

# block kernel 37
# arguments: ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active#37, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_1dcaf6058c2248f9a403a6c287ca5167(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v32)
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

# block kernel 38
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37_stored#106 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#109 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#111 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active#37, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#111, #start#3, D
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
    Finch.@finch_kernel function kernel_bc2f9c539f48471aab1463c53577ca4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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

# block kernel 39
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1808 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#48, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_8ae46741d78542e5a1a39875bfcdb1a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 40
# arguments: #active#37 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#48, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_89fab46fa2794d2e83553cf4ebecfb98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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

# block kernel 41
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#48_stored#113 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#114 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#117 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#48, #bucket#24, #delta#2, #hi#28, #lo#27, #push_pull_condition#119, #start#3, D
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
    Finch.@finch_kernel function kernel_22e8385211504709b4257eb8d4e9e465(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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

# block kernel 42
# arguments: #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#46 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#1984 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##D_reached#5_new#46, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #active_result#48, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_1e77ba5c239440259f345f84bf521ea1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 43
# arguments: #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#46 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##D_reached#5_new#46, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #active_result#48, #bucket#24, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_dfa2f0a1eaf345d9b929c8741edb2580(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 44
# arguments: #active_result#48 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#46 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#36 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#5_merged#47 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#36, ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
    Finch.@finch_kernel function kernel_8c30329b4b0a417bad015679e7c96095(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v37,v38)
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

# block kernel 45
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#39 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active#39, #bucket#24, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_6a46588a00e84fda98a49bdf4920b1d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30)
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

# block kernel 46
# arguments: #active#39 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#39_stored#121 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#124 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#125 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#126 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active#39, #bucket#24, #delta#2, #push_pull_condition#126, #start#3, D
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
    Finch.@finch_kernel function kernel_dd261f20c39b499ba43ea186277bcd7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 47
# arguments: #active#39 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2215 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#52, #bucket#24, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_870451e7c1e542ca9b3a6a9ecad14508(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 48
# arguments: #active#39 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active_result#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#52, #bucket#24, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_c504c4db3a36438baa6ce74918c1948b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 49
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##active_result#52_stored#128 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_stored#129 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#132 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_frontier#4, #D_reached#5, #G_H#13, #G_L#10, #active_result#52, #bucket#24, #delta#2, #push_pull_condition#134, #start#3, D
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
    Finch.@finch_kernel function kernel_50e797fdcad84d4aa42906642ca0c56e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

# block kernel 50
# arguments: #active_result#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2370 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#4_prev#38, ##D_reached#5_new#50, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #active_result#52, #bucket#24, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_553be4680b794b4e842c04db02a8928b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 51
# arguments: #active_result#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#4_prev#38, ##D_reached#5_new#50, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #active_result#52, #bucket#24, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_ee7c812fad8747479acb417f28b04706(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 52
# arguments: #active_result#52 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#5_new#50 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#4_prev#38 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#13_T#120 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#13_degree#123 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_L#10_T#98 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#10_degree#101 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#5_merged#51 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#4_prev#38, ##G_H#13_T#120, ##G_H#13_degree#123, ##G_L#10_T#98, ##G_L#10_degree#101, #D_reached#5, #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_a79aad0b9eee4550aeb51cc5cee8df5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v32)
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

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#147 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#147, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e98386761c41444899abb878bc631d47(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 54
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#145 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#145, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db8f994e74754a63bd7b634f709bc5af(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 55
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#40, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_60fc270f21144733b8ab8700379c9f2b(v0,v1,v2,v3,v4,v6,v8)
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

# block kernel 56
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#144 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#40, #G_T#135, #G_degree#138, #init_arg#144, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_bfc4cc7124c2451a83ca56b83c754119(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v0,v4,v5
    end
end)

# block kernel 57
# arguments: #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#142 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#40, #G_T#135, #G_degree#138, #changed#142, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0db38f2752b94b09aa32633f6a2ffdd9(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 58
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#143, #D_prev#40, #G_T#135, #G_degree#138, #active#41, D, D_new, G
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
    Finch.@finch_kernel function kernel_964bd3e985a043f9aa6d23757ea3cc80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v17)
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

# block kernel 59
# arguments: #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#41_stored#136 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_degree_sum#137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#139 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#143, #D_prev#40, #G_T#135, #G_degree#138, #active#41, #push_pull_condition#141, D, D_new, G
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
    Finch.@finch_kernel function kernel_0e1e6894542640db807ef31d9495a319(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 60
# arguments: #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#2658 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D_new_new#58, #D_prev#143, #D_prev#40, #G_T#135, #G_degree#138, D, D_new, G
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
    Finch.@finch_kernel function kernel_7b1c63e785b84a62a32855809f829dbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 61
# arguments: #active#41 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_new_new#58, #D_prev#143, #D_prev#40, #G_T#135, #G_degree#138, D, D_new, G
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
    Finch.@finch_kernel function kernel_6f76d4b1b1f1480dba81352c2cf13411(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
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

# block kernel 62
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#143 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#40 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#135 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_degree#138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_merged#59 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#142 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#40, #G_T#135, #G_degree#138, #changed#142, D, D_new, G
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
    Finch.@finch_kernel function kernel_993087ee43ac4d828841936ba1e3cea7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v20)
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function sssp(G, source)
    local _init_arg_0, D, _ok_32, _condition_33, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_31, _bucket_17, _remaining_18, _condition_23, _G_T_61, _G_degree_64, _lo_20, _hi_21, _D_frontier_4, _count_19, _condition_22, __D_frontier_4_prev_34, __D_frontier_4_stored_62, _push_pull_degree_sum_63, _push_pull_cost_65, _push_pull_cost_66, _push_pull_condition_67, _D_reached_5, _short_circuit_382, _active_35, __active_35_stored_69, _push_pull_degree_sum_70, _push_pull_cost_72, _push_pull_cost_73, _push_pull_condition_74, _active_result_44, _short_circuit_580, __active_result_44_stored_76, __D_frontier_4_stored_77, _push_pull_degree_sum_78, _push_pull_cost_80, _push_pull_cost_81, _push_pull_condition_82, __D_reached_5_new_42, _short_circuit_714, __D_reached_5_merged_43, _G_L_10, _G_H_13, _bucket_24, _remaining_25, _condition_30, _lo_27, _hi_28, _count_26, _condition_29, __D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _active_37, __active_37_stored_84, _push_pull_degree_sum_85, _push_pull_cost_87, _push_pull_cost_88, _push_pull_condition_89, _active_result_55, _short_circuit_1047, __active_result_55_stored_91, __D_frontier_4_stored_92, _push_pull_degree_sum_93, _push_pull_cost_95, _push_pull_cost_96, _push_pull_condition_97, __D_reached_5_new_53, _short_circuit_1193, __D_reached_5_merged_54, __D_frontier_4_prev_38, __G_L_10_T_98, __G_L_10_degree_101, __G_H_13_T_120, __G_H_13_degree_123, __D_frontier_4_stored_99, _push_pull_degree_sum_100, _push_pull_cost_102, _push_pull_cost_103, _push_pull_condition_104, _short_circuit_1540, __active_37_stored_106, _push_pull_degree_sum_107, _push_pull_cost_109, _push_pull_cost_110, _push_pull_condition_111, _active_result_48, _short_circuit_1808, __active_result_48_stored_113, __D_frontier_4_stored_114, _push_pull_degree_sum_115, _push_pull_cost_117, _push_pull_cost_118, _push_pull_condition_119, __D_reached_5_new_46, _short_circuit_1984, __D_reached_5_merged_47, _active_39, __active_39_stored_121, _push_pull_degree_sum_122, _push_pull_cost_124, _push_pull_cost_125, _push_pull_condition_126, _active_result_52, _short_circuit_2215, __active_result_52_stored_128, __D_frontier_4_stored_129, _push_pull_degree_sum_130, _push_pull_cost_132, _push_pull_cost_133, _push_pull_condition_134, __D_reached_5_new_50, _short_circuit_2370, __D_reached_5_merged_51, _init_arg_147, _changed_145, _D_prev_40, D_new, _G_T_135, _G_degree_138, _init_arg_144, _changed_142, _D_prev_143, _active_41, __active_41_stored_136, _push_pull_degree_sum_137, _push_pull_cost_139, _push_pull_cost_140, _push_pull_condition_141, _D_new_new_58, _short_circuit_2658, _D_new_merged_59
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_6aa39fa541ab40b7b46923365c1d606f(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _ok_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_33 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_33, D, G, ) = kernel_f19f120bfb904fbba80b318ad70d1f4b(D, source, G, _ok_32, _condition_33, finch_size(G, 0), finch_size(G, 1))
    _ok_32 = glam_release!(_ok_32, glam_args)
    if _condition_33[]
        _condition_33 = glam_release!(_condition_33, glam_args)
        _total_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_31 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_31, _delta_2, _start_3, D, G, ) = kernel_58518cda0edb43b4bdf977cf52152612(G, D, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_31, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_7 = glam_release!(_count_7, glam_args)
        _ok_16 = glam_release!(_ok_16, glam_args)
        _total_6 = glam_release!(_total_6, glam_args)
        if _condition_31[]
            _condition_31 = glam_release!(_condition_31, glam_args)
            _bucket_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_a2ad1984fd54411085fcf4db797abfcf(_delta_2, _start_3, D, G, _bucket_17, _remaining_18, _condition_23)
            _remaining_18 = glam_release!(_remaining_18, glam_args)
            _G_T_61 = glam_transpose(G)
            _G_degree_64 = glam_out_degree(G)
            while _condition_23[]
                _condition_23 = glam_release!(_condition_23, glam_args)
                _lo_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_4, _G_T_61, _G_degree_64, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_8b426c08c89540a3a1afc9bdc3a51bcc(_start_3, _bucket_17, _delta_2, D, _G_T_61, _G_degree_64, G, _lo_20, _hi_21, _D_frontier_4, _count_19, _condition_22, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                _count_19 = glam_release!(_count_19, glam_args)
                while _condition_22[]
                    _condition_22 = glam_release!(_condition_22, glam_args)
                    __D_frontier_4_prev_34 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_4, 0), ))
                    (__D_frontier_4_prev_34, _D_frontier_4, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_82029363772b452d94c22691bbc41ebb(_D_frontier_4, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, __D_frontier_4_prev_34, finch_size(_D_frontier_4, 0))
                    __D_frontier_4_stored_62 = glam_stored(_D_frontier_4)
                    _push_pull_degree_sum_63 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_65 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_66 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_67 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_34, _D_frontier_4, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _push_pull_condition_67, _start_3, D, G, ) = kernel_711f4e12c8644b6ea618dd82f85b4e8a(_D_frontier_4, _G_degree_64, _G_T_61, __D_frontier_4_stored_62, G, __D_frontier_4_prev_34, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _push_pull_degree_sum_63, _push_pull_cost_65, _push_pull_cost_66, _push_pull_condition_67, finch_size(_D_frontier_4, 0))
                    __D_frontier_4_stored_62 = glam_release!(__D_frontier_4_stored_62, glam_args)
                    _push_pull_cost_65 = glam_release!(_push_pull_cost_65, glam_args)
                    _push_pull_cost_66 = glam_release!(_push_pull_cost_66, glam_args)
                    _push_pull_degree_sum_63 = glam_release!(_push_pull_degree_sum_63, glam_args)
                    if _push_pull_condition_67[]
                        _push_pull_condition_67 = glam_release!(_push_pull_condition_67, glam_args)
                        _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_61, 0), ))
                        _short_circuit_382 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_4_prev_34, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_f83ffa27901347cc9404c9da7e977281(_D_frontier_4, _G_T_61, __D_frontier_4_prev_34, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, _D_reached_5, _short_circuit_382, finch_size(_D_frontier_4, 0), finch_size(_G_T_61, 0))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        _short_circuit_382 = glam_release!(_short_circuit_382, glam_args)
                    else
                        _push_pull_condition_67 = glam_release!(_push_pull_condition_67, glam_args)
                        _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_frontier_4_prev_34, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_92a65e534bfe42179be8e17e04dbbe32(_D_frontier_4, G, __D_frontier_4_prev_34, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _D_reached_5, finch_size(_D_frontier_4, 0), finch_size(G, 1))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                    end
                    _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_reached_5, 0), ))
                    _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_82613c4f678f41dcae502b7ebab08c91(_D_reached_5, _lo_20, _hi_21, D, __D_frontier_4_prev_34, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _start_3, G, _D_frontier_4, _count_19, _condition_22, finch_size(_D_reached_5, 0), finch_size(_D_frontier_4, 0))
                    _count_19 = glam_release!(_count_19, glam_args)
                    while _condition_22[]
                        _condition_22 = glam_release!(_condition_22, glam_args)
                        _active_35 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_frontier_4_prev_34, 0), ))
                        (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _active_35, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_7a7b8288566b47f28b3a5f9be802948a(__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, _active_35, finch_size(__D_frontier_4_prev_34, 0), finch_size(_active_35, 0))
                        __active_35_stored_69 = glam_stored(_active_35)
                        _push_pull_degree_sum_70 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_72 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_73 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_74 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _active_35, _bucket_17, _delta_2, _hi_21, _lo_20, _push_pull_condition_74, _start_3, D, G, ) = kernel_e6afda1a114245448bfb896610793d7b(_active_35, _G_degree_64, _G_T_61, __active_35_stored_69, G, __D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _push_pull_degree_sum_70, _push_pull_cost_72, _push_pull_cost_73, _push_pull_condition_74, finch_size(_active_35, 0))
                        __active_35_stored_69 = glam_release!(__active_35_stored_69, glam_args)
                        _push_pull_cost_72 = glam_release!(_push_pull_cost_72, glam_args)
                        _push_pull_cost_73 = glam_release!(_push_pull_cost_73, glam_args)
                        _push_pull_degree_sum_70 = glam_release!(_push_pull_degree_sum_70, glam_args)
                        if _push_pull_condition_74[]
                            _push_pull_condition_74 = glam_release!(_push_pull_condition_74, glam_args)
                            _active_result_44 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_61, 0), ))
                            _short_circuit_580 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _active_result_44, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_9719c940f1584d8db558f0da8c864608(_active_35, _G_T_61, __D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, _active_result_44, _short_circuit_580, finch_size(_active_35, 0), finch_size(_G_T_61, 0))
                            _active_35 = glam_release!(_active_35, glam_args)
                            _short_circuit_580 = glam_release!(_short_circuit_580, glam_args)
                        else
                            _push_pull_condition_74 = glam_release!(_push_pull_condition_74, glam_args)
                            _active_result_44 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _active_result_44, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_e08bceb03e3645dbbfccac7ade3f677b(_active_35, G, __D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _active_result_44, finch_size(_active_35, 0), finch_size(G, 1))
                            _active_35 = glam_release!(_active_35, glam_args)
                        end
                        __active_result_44_stored_76 = glam_stored(_active_result_44)
                        __D_frontier_4_stored_77 = glam_stored(_D_frontier_4)
                        _push_pull_degree_sum_78 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_80 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_81 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_82 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _active_result_44, _bucket_17, _delta_2, _hi_21, _lo_20, _push_pull_condition_82, _start_3, D, G, ) = kernel_8d0205eb19dd4c61aac0d4f39cc15f98(_D_frontier_4, _G_degree_64, __active_result_44_stored_76, _G_T_61, __D_frontier_4_stored_77, G, __D_frontier_4_prev_34, _D_reached_5, _active_result_44, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, _push_pull_degree_sum_78, _push_pull_cost_80, _push_pull_cost_81, _push_pull_condition_82, finch_size(_D_frontier_4, 0))
                        __D_frontier_4_stored_77 = glam_release!(__D_frontier_4_stored_77, glam_args)
                        __active_result_44_stored_76 = glam_release!(__active_result_44_stored_76, glam_args)
                        _push_pull_cost_80 = glam_release!(_push_pull_cost_80, glam_args)
                        _push_pull_cost_81 = glam_release!(_push_pull_cost_81, glam_args)
                        _push_pull_degree_sum_78 = glam_release!(_push_pull_degree_sum_78, glam_args)
                        if _push_pull_condition_82[]
                            _push_pull_condition_82 = glam_release!(_push_pull_condition_82, glam_args)
                            __D_reached_5_new_42 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                            _short_circuit_714 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_4_prev_34, __D_reached_5_new_42, _D_reached_5, _G_T_61, _G_degree_64, _active_result_44, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_fb5950d2273f46b488662e7bc05ba7a2(_active_result_44, _D_frontier_4, _G_T_61, __D_frontier_4_prev_34, _D_reached_5, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, __D_reached_5_new_42, _short_circuit_714, finch_size(_active_result_44, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            _short_circuit_714 = glam_release!(_short_circuit_714, glam_args)
                        else
                            _push_pull_condition_82 = glam_release!(_push_pull_condition_82, glam_args)
                            __D_reached_5_new_42 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                            (__D_frontier_4_prev_34, __D_reached_5_new_42, _D_reached_5, _G_T_61, _G_degree_64, _active_result_44, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_7b0e7f4a0df04694a468503669862b17(_active_result_44, _D_frontier_4, G, __D_frontier_4_prev_34, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _hi_21, _lo_20, _start_3, D, __D_reached_5_new_42, finch_size(_active_result_44, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        end
                        __D_reached_5_merged_43 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                        _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_44, 0), ))
                        _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_5, glam_args)
                        (__D_frontier_4_prev_34, _D_frontier_4, _D_reached_5, _G_T_61, _G_degree_64, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_cee79899362d4e96a39b46f252a7199f(_active_result_44, __D_reached_5_new_42, _D_reached_5, _lo_20, _hi_21, D, __D_frontier_4_prev_34, _G_T_61, _G_degree_64, _bucket_17, _delta_2, _start_3, G, __D_reached_5_merged_43, _D_frontier_4, _count_19, _condition_22, finch_size(_active_result_44, 0), finch_size(__D_reached_5_merged_43, 0), finch_size(_D_frontier_4, 0))
                        __D_reached_5_new_42 = glam_release!(__D_reached_5_new_42, glam_args)
                        _active_result_44 = glam_release!(_active_result_44, glam_args)
                        _count_19 = glam_release!(_count_19, glam_args)
                    end
                    _condition_22 = glam_release!(_condition_22, glam_args)
                    break
                end
                _condition_22 = glam_release!(_condition_22, glam_args)
                _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_T_61, _G_degree_64, _bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_d19d2cdf9290417ea12a7675d5bdc3b8(_bucket_17, D, _start_3, _delta_2, _G_T_61, _G_degree_64, G, _remaining_18, _condition_23, finch_size(D, 0))
                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                _hi_21 = glam_release!(_hi_21, glam_args)
                _lo_20 = glam_release!(_lo_20, glam_args)
                _remaining_18 = glam_release!(_remaining_18, glam_args)
            end
            _condition_23 = glam_release!(_condition_23, glam_args)
            _G_T_61 = glam_release!(_G_T_61, glam_args)
            _G_degree_64 = glam_release!(_G_degree_64, glam_args)
            _bucket_17 = glam_release!(_bucket_17, glam_args)
            _delta_2 = glam_release!(_delta_2, glam_args)
            _start_3 = glam_release!(_start_3, glam_args)
        else
            _condition_31 = glam_release!(_condition_31, glam_args)
            _G_L_10 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_24 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_ff50886d79fd49f9b59b1a42f253638a(_delta_2, G, _start_3, D, _G_L_10, _G_H_13, _bucket_24, _remaining_25, _condition_30, finch_size(G, 0), finch_size(G, 1))
            _remaining_25 = glam_release!(_remaining_25, glam_args)
            while _condition_30[]
                _condition_30 = glam_release!(_condition_30, glam_args)
                _lo_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_28 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_1d970c32636d4f838131babd6ad95f6b(_start_3, _bucket_24, _delta_2, D, _G_H_13, _G_L_10, _lo_27, _hi_28, _D_frontier_4, _count_26, _condition_29, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                _count_26 = glam_release!(_count_26, glam_args)
                while _condition_29[]
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    __D_frontier_4_prev_36 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_4, 0), ))
                    _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_4, 0), ))
                    _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_4_prev_36, _D_frontier_4 = _D_frontier_4, __D_frontier_4_prev_36
                    (__D_frontier_4_prev_36, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_03d2f396b93e4a719378ab7ffff47120(_D_frontier_4, _G_L_10, _lo_27, _hi_28, D, _G_H_13, _bucket_24, _delta_2, _start_3, __D_frontier_4_prev_36, _D_reached_5, _count_26, _condition_29, finch_size(_D_frontier_4, 0), finch_size(_G_L_10, 1), finch_size(__D_frontier_4_prev_36, 0), finch_size(_D_reached_5, 0))
                    _count_26 = glam_release!(_count_26, glam_args)
                    __G_L_10_T_83 = glam_transpose(_G_L_10)
                    __G_L_10_degree_86 = glam_out_degree(_G_L_10)
                    while _condition_29[]
                        _condition_29 = glam_release!(_condition_29, glam_args)
                        _active_37 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_frontier_4_prev_36, 0), ))
                        (__D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_37, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_289614dfa3ca4d88bfcd75d00e35c69c(__D_frontier_4_prev_36, _D_frontier_4, __G_L_10_T_83, __G_L_10_degree_86, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_37, finch_size(__D_frontier_4_prev_36, 0), finch_size(_active_37, 0))
                        __active_37_stored_84 = glam_stored(_active_37)
                        _push_pull_degree_sum_85 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_87 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_88 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_89 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_37, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_89, _start_3, D, ) = kernel_616060856b3940b396fa45c1ae450a13(_active_37, __G_L_10_degree_86, __G_L_10_T_83, __active_37_stored_84, _G_L_10, __D_frontier_4_prev_36, _D_frontier_4, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_degree_sum_85, _push_pull_cost_87, _push_pull_cost_88, _push_pull_condition_89, finch_size(_active_37, 0))
                        __active_37_stored_84 = glam_release!(__active_37_stored_84, glam_args)
                        _push_pull_cost_87 = glam_release!(_push_pull_cost_87, glam_args)
                        _push_pull_cost_88 = glam_release!(_push_pull_cost_88, glam_args)
                        _push_pull_degree_sum_85 = glam_release!(_push_pull_degree_sum_85, glam_args)
                        if _push_pull_condition_89[]
                            _push_pull_condition_89 = glam_release!(_push_pull_condition_89, glam_args)
                            _active_result_55 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__G_L_10_T_83, 0), ))
                            _short_circuit_1047 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_cea676e044c54b11a9f5af5e2b9e2820(_active_37, __G_L_10_T_83, __D_frontier_4_prev_36, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_result_55, _short_circuit_1047, finch_size(_active_37, 0), finch_size(__G_L_10_T_83, 0))
                            _active_37 = glam_release!(_active_37, glam_args)
                            _short_circuit_1047 = glam_release!(_short_circuit_1047, glam_args)
                        else
                            _push_pull_condition_89 = glam_release!(_push_pull_condition_89, glam_args)
                            _active_result_55 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_10, 1), ))
                            (__D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_0e3f18676e6748c99747010c32c6a69f(_active_37, _G_L_10, __D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_result_55, finch_size(_active_37, 0), finch_size(_G_L_10, 1))
                            _active_37 = glam_release!(_active_37, glam_args)
                        end
                        __active_result_55_stored_91 = glam_stored(_active_result_55)
                        __D_frontier_4_stored_92 = glam_stored(_D_frontier_4)
                        _push_pull_degree_sum_93 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_95 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_96 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_97 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_97, _start_3, D, ) = kernel_d28c76a2758542409d705af3b57d2fe7(_D_frontier_4, __G_L_10_degree_86, __active_result_55_stored_91, __G_L_10_T_83, __D_frontier_4_stored_92, _G_L_10, __D_frontier_4_prev_36, _D_reached_5, _G_H_13, _active_result_55, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_degree_sum_93, _push_pull_cost_95, _push_pull_cost_96, _push_pull_condition_97, finch_size(_D_frontier_4, 0))
                        __D_frontier_4_stored_92 = glam_release!(__D_frontier_4_stored_92, glam_args)
                        __active_result_55_stored_91 = glam_release!(__active_result_55_stored_91, glam_args)
                        _push_pull_cost_95 = glam_release!(_push_pull_cost_95, glam_args)
                        _push_pull_cost_96 = glam_release!(_push_pull_cost_96, glam_args)
                        _push_pull_degree_sum_93 = glam_release!(_push_pull_degree_sum_93, glam_args)
                        if _push_pull_condition_97[]
                            _push_pull_condition_97 = glam_release!(_push_pull_condition_97, glam_args)
                            __D_reached_5_new_53 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_55, 0), ))
                            _short_circuit_1193 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_4_prev_36, __D_reached_5_new_53, __G_L_10_T_83, __G_L_10_degree_86, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_15c6f7c0ecc4412892af26f14fa185be(_active_result_55, _D_frontier_4, __G_L_10_T_83, __D_frontier_4_prev_36, __G_L_10_degree_86, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_53, _short_circuit_1193, finch_size(_active_result_55, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            _short_circuit_1193 = glam_release!(_short_circuit_1193, glam_args)
                        else
                            _push_pull_condition_97 = glam_release!(_push_pull_condition_97, glam_args)
                            __D_reached_5_new_53 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_55, 0), ))
                            (__D_frontier_4_prev_36, __D_reached_5_new_53, __G_L_10_T_83, __G_L_10_degree_86, _D_reached_5, _G_H_13, _G_L_10, _active_result_55, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_71014d742c0b45ba9c71055eb09e5732(_active_result_55, _D_frontier_4, _G_L_10, __D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_53, finch_size(_active_result_55, 0), finch_size(_D_frontier_4, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        end
                        __D_reached_5_merged_54 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_55, 0), ))
                        _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_55, 0), ))
                        _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_5, glam_args)
                        (__D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_86b1bd7624174037b6498b4952d7ab06(_active_result_55, __D_reached_5_new_53, _D_reached_5, _lo_27, _hi_28, D, __D_frontier_4_prev_36, __G_L_10_T_83, __G_L_10_degree_86, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, __D_reached_5_merged_54, _D_frontier_4, _count_26, _condition_29, finch_size(_active_result_55, 0), finch_size(__D_reached_5_merged_54, 0), finch_size(_D_frontier_4, 0))
                        __D_reached_5_new_53 = glam_release!(__D_reached_5_new_53, glam_args)
                        _active_result_55 = glam_release!(_active_result_55, glam_args)
                        _count_26 = glam_release!(_count_26, glam_args)
                    end
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    break
                end
                _condition_29 = glam_release!(_condition_29, glam_args)
                _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_4_prev_38, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_7a7e2f8106624018a9896f214f1984df(D, _lo_27, _hi_28, _G_H_13, _bucket_24, _start_3, _delta_2, _G_L_10, _D_frontier_4, _D_reached_5, _remaining_25, _condition_30, finch_size(D, 0), finch_size(_G_H_13, 1), finch_size(_D_frontier_4, 0), finch_size(_D_reached_5, 0))
                _hi_28 = glam_release!(_hi_28, glam_args)
                _lo_27 = glam_release!(_lo_27, glam_args)
                _remaining_25 = glam_release!(_remaining_25, glam_args)
                __G_L_10_T_98 = glam_transpose(_G_L_10)
                __G_L_10_degree_101 = glam_out_degree(_G_L_10)
                __G_H_13_T_120 = glam_transpose(_G_H_13)
                __G_H_13_degree_123 = glam_out_degree(_G_H_13)
                while _condition_30[]
                    _condition_30 = glam_release!(_condition_30, glam_args)
                    _lo_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_28 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_c5e4c5bc400b41a2a5a9f4147a6bfa1e(_start_3, _bucket_24, _delta_2, D, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _lo_27, _hi_28, _D_frontier_4, _count_26, _condition_29, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                    _count_26 = glam_release!(_count_26, glam_args)
                    while _condition_29[]
                        _condition_29 = glam_release!(_condition_29, glam_args)
                        __D_frontier_4_prev_36 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_4, 0), ))
                        (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_255c2bbb5ed94d12962e1c4075f17ab0(_D_frontier_4, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_frontier_4_prev_36, finch_size(_D_frontier_4, 0))
                        _D_reached_5 = glam_release!(_D_reached_5, glam_args)
                        __D_frontier_4_stored_99 = glam_stored(_D_frontier_4)
                        _push_pull_degree_sum_100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_102 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _push_pull_cost_103 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_104, _start_3, D, ) = kernel_fdcf5b578e734756b0a563c5ff0f97eb(_D_frontier_4, __G_L_10_degree_101, __G_L_10_T_98, __D_frontier_4_stored_99, _G_L_10, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_degree_sum_100, _push_pull_cost_102, _push_pull_cost_103, _push_pull_condition_104, finch_size(_D_frontier_4, 0))
                        __D_frontier_4_stored_99 = glam_release!(__D_frontier_4_stored_99, glam_args)
                        _push_pull_cost_102 = glam_release!(_push_pull_cost_102, glam_args)
                        _push_pull_cost_103 = glam_release!(_push_pull_cost_103, glam_args)
                        _push_pull_degree_sum_100 = glam_release!(_push_pull_degree_sum_100, glam_args)
                        if _push_pull_condition_104[]
                            _push_pull_condition_104 = glam_release!(_push_pull_condition_104, glam_args)
                            _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__G_L_10_T_98, 0), ))
                            _short_circuit_1540 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_24aac90e0da24d7abeb90936047d49cf(_D_frontier_4, __G_L_10_T_98, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_degree_101, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _D_reached_5, _short_circuit_1540, finch_size(_D_frontier_4, 0), finch_size(__G_L_10_T_98, 0))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            _short_circuit_1540 = glam_release!(_short_circuit_1540, glam_args)
                        else
                            _push_pull_condition_104 = glam_release!(_push_pull_condition_104, glam_args)
                            _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_10, 1), ))
                            (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_cdb2782d6bea429bb3ee88ccb80295f0(_D_frontier_4, _G_L_10, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _D_reached_5, finch_size(_D_frontier_4, 0), finch_size(_G_L_10, 1))
                            _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        end
                        _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_reached_5, 0), ))
                        _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_ecb0a9083f704b4391fa496bf4cac26c(_D_reached_5, _lo_27, _hi_28, D, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, _D_frontier_4, _count_26, _condition_29, finch_size(_D_reached_5, 0), finch_size(_D_frontier_4, 0))
                        _count_26 = glam_release!(_count_26, glam_args)
                        while _condition_29[]
                            _condition_29 = glam_release!(_condition_29, glam_args)
                            _active_37 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_frontier_4_prev_36, 0), ))
                            (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_37, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_1dcaf6058c2248f9a403a6c287ca5167(__D_frontier_4_prev_36, _D_frontier_4, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_37, finch_size(__D_frontier_4_prev_36, 0), finch_size(_active_37, 0))
                            __active_37_stored_106 = glam_stored(_active_37)
                            _push_pull_degree_sum_107 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_109 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _push_pull_cost_110 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_111 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_37, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_111, _start_3, D, ) = kernel_bc2f9c539f48471aab1463c53577ca4f(_active_37, __G_L_10_degree_101, __G_L_10_T_98, __active_37_stored_106, _G_L_10, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, _D_frontier_4, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_degree_sum_107, _push_pull_cost_109, _push_pull_cost_110, _push_pull_condition_111, finch_size(_active_37, 0))
                            __active_37_stored_106 = glam_release!(__active_37_stored_106, glam_args)
                            _push_pull_cost_109 = glam_release!(_push_pull_cost_109, glam_args)
                            _push_pull_cost_110 = glam_release!(_push_pull_cost_110, glam_args)
                            _push_pull_degree_sum_107 = glam_release!(_push_pull_degree_sum_107, glam_args)
                            if _push_pull_condition_111[]
                                _push_pull_condition_111 = glam_release!(_push_pull_condition_111, glam_args)
                                _active_result_48 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__G_L_10_T_98, 0), ))
                                _short_circuit_1808 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_48, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_8ae46741d78542e5a1a39875bfcdb1a7(_active_37, __G_L_10_T_98, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_result_48, _short_circuit_1808, finch_size(_active_37, 0), finch_size(__G_L_10_T_98, 0))
                                _active_37 = glam_release!(_active_37, glam_args)
                                _short_circuit_1808 = glam_release!(_short_circuit_1808, glam_args)
                            else
                                _push_pull_condition_111 = glam_release!(_push_pull_condition_111, glam_args)
                                _active_result_48 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_10, 1), ))
                                (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_48, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_89fab46fa2794d2e83553cf4ebecfb98(_active_37, _G_L_10, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _active_result_48, finch_size(_active_37, 0), finch_size(_G_L_10, 1))
                                _active_37 = glam_release!(_active_37, glam_args)
                            end
                            __active_result_48_stored_113 = glam_stored(_active_result_48)
                            __D_frontier_4_stored_114 = glam_stored(_D_frontier_4)
                            _push_pull_degree_sum_115 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_117 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _push_pull_cost_118 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_48, _bucket_24, _delta_2, _hi_28, _lo_27, _push_pull_condition_119, _start_3, D, ) = kernel_22e8385211504709b4257eb8d4e9e465(_D_frontier_4, __G_L_10_degree_101, __active_result_48_stored_113, __G_L_10_T_98, __D_frontier_4_stored_114, _G_L_10, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, _D_reached_5, _G_H_13, _active_result_48, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, _push_pull_degree_sum_115, _push_pull_cost_117, _push_pull_cost_118, _push_pull_condition_119, finch_size(_D_frontier_4, 0))
                            __D_frontier_4_stored_114 = glam_release!(__D_frontier_4_stored_114, glam_args)
                            __active_result_48_stored_113 = glam_release!(__active_result_48_stored_113, glam_args)
                            _push_pull_cost_117 = glam_release!(_push_pull_cost_117, glam_args)
                            _push_pull_cost_118 = glam_release!(_push_pull_cost_118, glam_args)
                            _push_pull_degree_sum_115 = glam_release!(_push_pull_degree_sum_115, glam_args)
                            if _push_pull_condition_119[]
                                _push_pull_condition_119 = glam_release!(_push_pull_condition_119, glam_args)
                                __D_reached_5_new_46 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                                _short_circuit_1984 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __D_reached_5_new_46, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _active_result_48, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_1e77ba5c239440259f345f84bf521ea1(_active_result_48, _D_frontier_4, __G_L_10_T_98, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_46, _short_circuit_1984, finch_size(_active_result_48, 0), finch_size(_D_frontier_4, 0))
                                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                                _short_circuit_1984 = glam_release!(_short_circuit_1984, glam_args)
                            else
                                _push_pull_condition_119 = glam_release!(_push_pull_condition_119, glam_args)
                                __D_reached_5_new_46 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                                (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __D_reached_5_new_46, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _active_result_48, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_dfa2f0a1eaf345d9b929c8741edb2580(_active_result_48, _D_frontier_4, _G_L_10, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _bucket_24, _delta_2, _hi_28, _lo_27, _start_3, D, __D_reached_5_new_46, finch_size(_active_result_48, 0), finch_size(_D_frontier_4, 0))
                                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                            end
                            __D_reached_5_merged_47 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                            _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_48, 0), ))
                            _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_5, glam_args)
                            (__D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_8c30329b4b0a417bad015679e7c96095(_active_result_48, __D_reached_5_new_46, _D_reached_5, _lo_27, _hi_28, D, __D_frontier_4_prev_36, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, __D_reached_5_merged_47, _D_frontier_4, _count_26, _condition_29, finch_size(_active_result_48, 0), finch_size(__D_reached_5_merged_47, 0), finch_size(_D_frontier_4, 0))
                            __D_reached_5_new_46 = glam_release!(__D_reached_5_new_46, glam_args)
                            _active_result_48 = glam_release!(_active_result_48, glam_args)
                            _count_26 = glam_release!(_count_26, glam_args)
                        end
                        _condition_29 = glam_release!(_condition_29, glam_args)
                        break
                    end
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_39 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_39, _bucket_24, _delta_2, _start_3, D, ) = kernel_6a46588a00e84fda98a49bdf4920b1d4(D, _lo_27, _hi_28, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, _D_frontier_4, _active_39, finch_size(D, 0), finch_size(__D_frontier_4_prev_38, 0), finch_size(_active_39, 0))
                    _hi_28 = glam_release!(_hi_28, glam_args)
                    _lo_27 = glam_release!(_lo_27, glam_args)
                    __active_39_stored_121 = glam_stored(_active_39)
                    _push_pull_degree_sum_122 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_124 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_125 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_39, _bucket_24, _delta_2, _push_pull_condition_126, _start_3, D, ) = kernel_dd261f20c39b499ba43ea186277bcd7a(_active_39, __G_H_13_degree_123, __G_H_13_T_120, __active_39_stored_121, _G_H_13, __D_frontier_4_prev_38, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_L_10, _bucket_24, _delta_2, _start_3, D, _push_pull_degree_sum_122, _push_pull_cost_124, _push_pull_cost_125, _push_pull_condition_126, finch_size(_active_39, 0))
                    __active_39_stored_121 = glam_release!(__active_39_stored_121, glam_args)
                    _push_pull_cost_124 = glam_release!(_push_pull_cost_124, glam_args)
                    _push_pull_cost_125 = glam_release!(_push_pull_cost_125, glam_args)
                    _push_pull_degree_sum_122 = glam_release!(_push_pull_degree_sum_122, glam_args)
                    if _push_pull_condition_126[]
                        _push_pull_condition_126 = glam_release!(_push_pull_condition_126, glam_args)
                        _active_result_52 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__G_H_13_T_120, 0), ))
                        _short_circuit_2215 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_52, _bucket_24, _delta_2, _start_3, D, ) = kernel_870451e7c1e542ca9b3a6a9ecad14508(_active_39, __G_H_13_T_120, __D_frontier_4_prev_38, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, D, _active_result_52, _short_circuit_2215, finch_size(_active_39, 0), finch_size(__G_H_13_T_120, 0))
                        _active_39 = glam_release!(_active_39, glam_args)
                        _short_circuit_2215 = glam_release!(_short_circuit_2215, glam_args)
                    else
                        _push_pull_condition_126 = glam_release!(_push_pull_condition_126, glam_args)
                        _active_result_52 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_13, 1), ))
                        (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_52, _bucket_24, _delta_2, _start_3, D, ) = kernel_c504c4db3a36438baa6ce74918c1948b(_active_39, _G_H_13, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_L_10, _bucket_24, _delta_2, _start_3, D, _active_result_52, finch_size(_active_39, 0), finch_size(_G_H_13, 1))
                        _active_39 = glam_release!(_active_39, glam_args)
                    end
                    __active_result_52_stored_128 = glam_stored(_active_result_52)
                    __D_frontier_4_stored_129 = glam_stored(_D_frontier_4)
                    _push_pull_degree_sum_130 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_132 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _push_pull_cost_133 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_frontier_4, _D_reached_5, _G_H_13, _G_L_10, _active_result_52, _bucket_24, _delta_2, _push_pull_condition_134, _start_3, D, ) = kernel_50e797fdcad84d4aa42906642ca0c56e(_D_frontier_4, __G_H_13_degree_123, __active_result_52_stored_128, __G_H_13_T_120, __D_frontier_4_stored_129, _G_H_13, __D_frontier_4_prev_38, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_L_10, _active_result_52, _bucket_24, _delta_2, _start_3, D, _push_pull_degree_sum_130, _push_pull_cost_132, _push_pull_cost_133, _push_pull_condition_134, finch_size(_D_frontier_4, 0))
                    __D_frontier_4_stored_129 = glam_release!(__D_frontier_4_stored_129, glam_args)
                    __active_result_52_stored_128 = glam_release!(__active_result_52_stored_128, glam_args)
                    _push_pull_cost_132 = glam_release!(_push_pull_cost_132, glam_args)
                    _push_pull_cost_133 = glam_release!(_push_pull_cost_133, glam_args)
                    _push_pull_degree_sum_130 = glam_release!(_push_pull_degree_sum_130, glam_args)
                    if _push_pull_condition_134[]
                        _push_pull_condition_134 = glam_release!(_push_pull_condition_134, glam_args)
                        __D_reached_5_new_50 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_52, 0), ))
                        _short_circuit_2370 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_4_prev_38, __D_reached_5_new_50, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _active_result_52, _bucket_24, _delta_2, _start_3, D, ) = kernel_553be4680b794b4e842c04db02a8928b(_active_result_52, _D_frontier_4, __G_H_13_T_120, __D_frontier_4_prev_38, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _delta_2, _start_3, D, __D_reached_5_new_50, _short_circuit_2370, finch_size(_active_result_52, 0), finch_size(_D_frontier_4, 0))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                        _short_circuit_2370 = glam_release!(_short_circuit_2370, glam_args)
                    else
                        _push_pull_condition_134 = glam_release!(_push_pull_condition_134, glam_args)
                        __D_reached_5_new_50 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_52, 0), ))
                        (__D_frontier_4_prev_38, __D_reached_5_new_50, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _active_result_52, _bucket_24, _delta_2, _start_3, D, ) = kernel_ee7c812fad8747479acb417f28b04706(_active_result_52, _D_frontier_4, _G_H_13, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_L_10, _bucket_24, _delta_2, _start_3, D, __D_reached_5_new_50, finch_size(_active_result_52, 0), finch_size(_D_frontier_4, 0))
                        _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                    end
                    __D_reached_5_merged_51 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_52, 0), ))
                    _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_5, glam_args)
                    (__D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _D_reached_5, _G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_a79aad0b9eee4550aeb51cc5cee8df5e(_active_result_52, __D_reached_5_new_50, _D_reached_5, D, _bucket_24, _start_3, _delta_2, __D_frontier_4_prev_38, __G_H_13_T_120, __G_H_13_degree_123, __G_L_10_T_98, __G_L_10_degree_101, _G_H_13, _G_L_10, __D_reached_5_merged_51, _remaining_25, _condition_30, finch_size(_active_result_52, 0), finch_size(D, 0), finch_size(__D_reached_5_merged_51, 0))
                    __D_reached_5_new_50 = glam_release!(__D_reached_5_new_50, glam_args)
                    _active_result_52 = glam_release!(_active_result_52, glam_args)
                    _remaining_25 = glam_release!(_remaining_25, glam_args)
                end
                _condition_30 = glam_release!(_condition_30, glam_args)
                break
            end
            _condition_30 = glam_release!(_condition_30, glam_args)
            _G_H_13 = glam_release!(_G_H_13, glam_args)
            _G_L_10 = glam_release!(_G_L_10, glam_args)
            _bucket_24 = glam_release!(_bucket_24, glam_args)
            _delta_2 = glam_release!(_delta_2, glam_args)
            _start_3 = glam_release!(_start_3, glam_args)
        end
    else
        _condition_33 = glam_release!(_condition_33, glam_args)
        _init_arg_147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_147, D, G, ) = kernel_e98386761c41444899abb878bc631d47(D, G, _init_arg_147)
        _init_arg_147 = glam_release!(_init_arg_147, glam_args)
        _changed_145 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_145, D, G, ) = kernel_db8f994e74754a63bd7b634f709bc5af(D, G, _changed_145)
        while _changed_145[]
            _changed_145 = glam_release!(_changed_145, glam_args)
            _D_prev_40 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            (_D_prev_40, D, D_new, G, ) = kernel_60fc270f21144733b8ab8700379c9f2b(D, G, _D_prev_40, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _G_T_135 = glam_transpose(G)
            _G_degree_138 = glam_out_degree(G)
            _init_arg_144 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_40, _G_T_135, _G_degree_138, _init_arg_144, D, D_new, G, ) = kernel_bfc4cc7124c2451a83ca56b83c754119(D, _D_prev_40, _G_T_135, _G_degree_138, D_new, G, _init_arg_144)
            _init_arg_144 = glam_release!(_init_arg_144, glam_args)
            _changed_142 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_40, _G_T_135, _G_degree_138, _changed_142, D, D_new, G, ) = kernel_0db38f2752b94b09aa32633f6a2ffdd9(_D_prev_40, _G_T_135, _G_degree_138, D, D_new, G, _changed_142)
            while _changed_142[]
                _changed_142 = glam_release!(_changed_142, glam_args)
                _D_prev_143 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                _active_41 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                (_D_prev_143, _D_prev_40, _G_T_135, _G_degree_138, _active_41, D, D_new, G, ) = kernel_964bd3e985a043f9aa6d23757ea3cc80(D, _D_prev_40, _G_T_135, _G_degree_138, D_new, G, _D_prev_143, _active_41, finch_size(D, 0), finch_size(_D_prev_40, 0), finch_size(_active_41, 0))
                __active_41_stored_136 = glam_stored(_active_41)
                _push_pull_degree_sum_137 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_139 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _push_pull_cost_140 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_143, _D_prev_40, _G_T_135, _G_degree_138, _active_41, _push_pull_condition_141, D, D_new, G, ) = kernel_0e1e6894542640db807ef31d9495a319(_active_41, D, _G_degree_138, _G_T_135, __active_41_stored_136, G, _D_prev_143, _D_prev_40, D_new, _push_pull_degree_sum_137, _push_pull_cost_139, _push_pull_cost_140, _push_pull_condition_141, finch_size(_active_41, 0))
                __active_41_stored_136 = glam_release!(__active_41_stored_136, glam_args)
                _push_pull_cost_139 = glam_release!(_push_pull_cost_139, glam_args)
                _push_pull_cost_140 = glam_release!(_push_pull_cost_140, glam_args)
                _push_pull_degree_sum_137 = glam_release!(_push_pull_degree_sum_137, glam_args)
                if _push_pull_condition_141[]
                    _push_pull_condition_141 = glam_release!(_push_pull_condition_141, glam_args)
                    _D_new_new_58 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_T_135, 0), ))
                    _short_circuit_2658 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (_D_new_new_58, _D_prev_143, _D_prev_40, _G_T_135, _G_degree_138, D, D_new, G, ) = kernel_7b1c63e785b84a62a32855809f829dbf(_active_41, D, _G_T_135, _D_prev_143, _D_prev_40, _G_degree_138, D_new, G, _D_new_new_58, _short_circuit_2658, finch_size(_active_41, 0), finch_size(_G_T_135, 0))
                    _active_41 = glam_release!(_active_41, glam_args)
                    _short_circuit_2658 = glam_release!(_short_circuit_2658, glam_args)
                else
                    _push_pull_condition_141 = glam_release!(_push_pull_condition_141, glam_args)
                    _D_new_new_58 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), ))
                    (_D_new_new_58, _D_prev_143, _D_prev_40, _G_T_135, _G_degree_138, D, D_new, G, ) = kernel_6f76d4b1b1f1480dba81352c2cf13411(_active_41, D, G, _D_prev_143, _D_prev_40, _G_T_135, _G_degree_138, D_new, _D_new_new_58, finch_size(_active_41, 0), finch_size(G, 1))
                    _active_41 = glam_release!(_active_41, glam_args)
                end
                _D_new_merged_59 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), ))
                _changed_142 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                glam_release!(D_new, glam_args)
                (_D_prev_40, _G_T_135, _G_degree_138, _changed_142, D, D_new, G, ) = kernel_993087ee43ac4d828841936ba1e3cea7(D_new, _D_new_new_58, D, _D_prev_143, _D_prev_40, _G_T_135, _G_degree_138, G, _D_new_merged_59, _changed_142, finch_size(D_new, 0), finch_size(D, 0), finch_size(_D_new_merged_59, 0))
                _D_new_new_58 = glam_release!(_D_new_new_58, glam_args)
                _D_prev_143 = glam_release!(_D_prev_143, glam_args)
            end
            _changed_142 = glam_release!(_changed_142, glam_args)
            break
        end
        _changed_145 = glam_release!(_changed_145, glam_args)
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
