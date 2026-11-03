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
    Finch.@finch_kernel function kernel_76bd9173061344248efcc0e7029d7e4c(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_668d550da7474a9fb33599cdaf625435(v0,v1,v2,v3,v4,v6,v7)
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
    Finch.@finch_kernel function kernel_f64e4039d89e4e239cc14d6902417d56(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
    Finch.@finch_kernel function kernel_f51a7602be91477486ea0fb06d46a1fe(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#4, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_916b8e76236f447e99b3debc5e122549(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v5 .= 0.0
        v5[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v14 = 1:v10
            if !isequal(ifelse(Finch.and((v3[v14] >= v5[]),(v3[v14] < v6[])),v3[v14],Inf),Inf)
                v7[v14] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v14] >= v5[]),(v3[v14] < v6[])),v3[v14],Inf)
            end
        end
        v8 .= 0
        for v15 = 1:v13
            v8[] += !isequal(v7[v15],Inf)
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v7,v1,v9,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#19 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#4, #bucket#17, #condition#22, #delta#2, #hi#21, #lo#20, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_58783a35b57a478a9f25fd1265674965(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13,v15)
        v8 .= Inf
        for v16 = 1:v11
            if !isequal(v0[v16],Inf)
                for v17 = 1:v13
                    if !isequal((v0[v16] + v1[v17,v16]),Inf)
                        v8[v17] <<min>>= (v0[v16] + v1[v17,v16])
                    end
                end
            end
        end
        v0 .= Inf
        for v18 = 1:v15
            if !isequal(ifelse(Finch.and(Finch.and((v8[v18] >= v2[]),(v8[v18] < v3[])),!isequal(min(v8[v18],v4[v18]),v4[v18])),v8[v18],Inf),Inf)
                v0[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v8[v18] >= v2[]),(v8[v18] < v3[])),!isequal(min(v8[v18],v4[v18]),v4[v18])),v8[v18],Inf)
            end
        end
        for v19 = 1:v15
            v4[v19] <<min>>= v8[v19]
        end
        v9 .= 0
        for v20 = 1:v11
            v9[] += !isequal(v0[v20],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v0,v5,v10,v6,v3,v2,v7,v4,v1
    end
end)

# block kernel 6
# arguments: #bucket#17 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#17, #condition#23, #delta#2, #start#3, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
    Finch.@finch_kernel function kernel_ee3592dc0a6b4e3fab9114b916903583(v0,v1,v2,v3,v4,v5,v6,v7)
        v0[] += 1
        v5 .= 0
        for v10 = 1:v7
            v5[] += Finch.and((v1[v10] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v10],Inf))
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

# block kernel 7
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
    Finch.@finch_kernel function kernel_2ca70d4bed7248c58cc4b85d340af8be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 8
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
    Finch.@finch_kernel function kernel_621c40d7795047388b6c8dc465ad6bb8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 9
# arguments: #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#26 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#29 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#4, #G_H#13, #G_L#10, #bucket#24, #condition#29, #delta#2, #hi#28, #lo#27, #start#3, D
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
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ec17b99d561547b186f1c65b96538f71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v18)
        v9 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                for v20 = 1:v14
                    if !isequal((v0[v19] + v1[v20,v19]),Inf)
                        v9[v20] <<min>>= (v0[v19] + v1[v20,v19])
                    end
                end
            end
        end
        v0 .= Inf
        for v21 = 1:v18
            if !isequal(ifelse(Finch.and(Finch.and((v9[v21] >= v2[]),(v9[v21] < v3[])),!isequal(min(v9[v21],v4[v21]),v4[v21])),v9[v21],Inf),Inf)
                v0[v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v9[v21] >= v2[]),(v9[v21] < v3[])),!isequal(min(v9[v21],v4[v21]),v4[v21])),v9[v21],Inf)
            end
        end
        for v22 = 1:v18
            v4[v22] <<min>>= v9[v22]
        end
        v10 .= 0
        for v23 = 1:v12
            v10[] += !isequal(v0[v23],Inf)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v1,v6,v11,v7,v3,v2,v8,v4
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#27 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#24 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#3 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#4 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#5 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#25 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13, #G_L#10, #bucket#24, #condition#30, #delta#2, #start#3, D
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
    Finch.@finch_kernel function kernel_e68ef6b36436455a99c68a3ebdcb73d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#36 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#36, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c0e88f85f0f34701938819ef8ead4c67(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#34 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#34, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ddb16b8f0a4b44f9a7f5646485bf31c6(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#35 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#34 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#34, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_014492fd1db74260b7352339e6a51bd0(v0,v1,v2,v3,v4,v5,v7,v9)
        v2 .= Inf
        for v10 = 1:v5
            v2[v10] <<Finch.initwrite(Inf)>>= v0[v10]
        end
        v3 .= Inf
        for v11 = 1:v5
            if !isequal(v0[v11],Inf)
                for v12 = 1:v7
                    v3[v12] <<min>>= (v0[v11] + v1[v12,v11])
                end
            end
        end
        for v13 = 1:v9
            v0[v13] <<min>>= v3[v13]
        end
        v4 .= false
        for v14 = 1:v5
            v4[] |= !isequal(v0[v14],v2[v14])
        end
        return v4,v0,v1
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
    local _init_arg_0, D, _ok_32, _condition_33, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_31, _bucket_17, _remaining_18, _condition_23, _lo_20, _hi_21, _D_frontier_4, _count_19, _condition_22, _D_reached_5, _G_L_10, _G_H_13, _bucket_24, _remaining_25, _condition_30, _lo_27, _hi_28, _count_26, _condition_29, _init_arg_36, _changed_34, _D_prev_35, D_new
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_76bd9173061344248efcc0e7029d7e4c(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _ok_32 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_33 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_33, D, G, ) = kernel_668d550da7474a9fb33599cdaf625435(D, source, G, _ok_32, _condition_33, finch_size(G, 0), finch_size(G, 1))
    _ok_32 = glam_release!(_ok_32, glam_args)
    if _condition_33[]
        _condition_33 = glam_release!(_condition_33, glam_args)
        _total_6 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_7 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_3 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_31 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_31, _delta_2, _start_3, D, G, ) = kernel_f64e4039d89e4e239cc14d6902417d56(G, D, _total_6, _count_7, _delta_2, _start_3, _ok_16, _condition_31, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_7 = glam_release!(_count_7, glam_args)
        _ok_16 = glam_release!(_ok_16, glam_args)
        _total_6 = glam_release!(_total_6, glam_args)
        if _condition_31[]
            _condition_31 = glam_release!(_condition_31, glam_args)
            _bucket_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_f51a7602be91477486ea0fb06d46a1fe(_delta_2, _start_3, D, G, _bucket_17, _remaining_18, _condition_23)
            _remaining_18 = glam_release!(_remaining_18, glam_args)
            while _condition_23[]
                _condition_23 = glam_release!(_condition_23, glam_args)
                _lo_20 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_4, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_916b8e76236f447e99b3debc5e122549(_start_3, _bucket_17, _delta_2, D, G, _lo_20, _hi_21, _D_frontier_4, _count_19, _condition_22, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                _count_19 = glam_release!(_count_19, glam_args)
                while _condition_22[]
                    _condition_22 = glam_release!(_condition_22, glam_args)
                    _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_4, 0), ))
                    _count_19 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_4, _bucket_17, _condition_22, _delta_2, _hi_21, _lo_20, _start_3, D, G, ) = kernel_58783a35b57a478a9f25fd1265674965(_D_frontier_4, G, _lo_20, _hi_21, D, _bucket_17, _delta_2, _start_3, _D_reached_5, _count_19, _condition_22, finch_size(_D_frontier_4, 0), finch_size(G, 1), finch_size(_D_reached_5, 0))
                    _D_reached_5 = glam_release!(_D_reached_5, glam_args)
                    _count_19 = glam_release!(_count_19, glam_args)
                end
                _condition_22 = glam_release!(_condition_22, glam_args)
                _remaining_18 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_17, _condition_23, _delta_2, _start_3, D, G, ) = kernel_ee3592dc0a6b4e3fab9114b916903583(_bucket_17, D, _start_3, _delta_2, G, _remaining_18, _condition_23, finch_size(D, 0))
                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                _hi_21 = glam_release!(_hi_21, glam_args)
                _lo_20 = glam_release!(_lo_20, glam_args)
                _remaining_18 = glam_release!(_remaining_18, glam_args)
            end
            _condition_23 = glam_release!(_condition_23, glam_args)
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
            (_G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_2ca70d4bed7248c58cc4b85d340af8be(_delta_2, G, _start_3, D, _G_L_10, _G_H_13, _bucket_24, _remaining_25, _condition_30, finch_size(G, 0), finch_size(G, 1))
            _remaining_25 = glam_release!(_remaining_25, glam_args)
            while _condition_30[]
                _condition_30 = glam_release!(_condition_30, glam_args)
                _lo_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_28 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_621c40d7795047388b6c8dc465ad6bb8(_start_3, _bucket_24, _delta_2, D, _G_H_13, _G_L_10, _lo_27, _hi_28, _D_frontier_4, _count_26, _condition_29, finch_size(D, 0), finch_size(_D_frontier_4, 0))
                _count_26 = glam_release!(_count_26, glam_args)
                while _condition_29[]
                    _condition_29 = glam_release!(_condition_29, glam_args)
                    _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_4, 0), ))
                    _count_26 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_29 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_4, _G_H_13, _G_L_10, _bucket_24, _condition_29, _delta_2, _hi_28, _lo_27, _start_3, D, ) = kernel_ec17b99d561547b186f1c65b96538f71(_D_frontier_4, _G_L_10, _lo_27, _hi_28, D, _G_H_13, _bucket_24, _delta_2, _start_3, _D_reached_5, _count_26, _condition_29, finch_size(_D_frontier_4, 0), finch_size(_G_L_10, 1), finch_size(_D_reached_5, 0))
                    _D_reached_5 = glam_release!(_D_reached_5, glam_args)
                    _count_26 = glam_release!(_count_26, glam_args)
                end
                _condition_29 = glam_release!(_condition_29, glam_args)
                _D_frontier_4 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_5 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _remaining_25 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_13, _G_L_10, _bucket_24, _condition_30, _delta_2, _start_3, D, ) = kernel_e68ef6b36436455a99c68a3ebdcb73d4(D, _lo_27, _hi_28, _G_H_13, _bucket_24, _start_3, _delta_2, _G_L_10, _D_frontier_4, _D_reached_5, _remaining_25, _condition_30, finch_size(D, 0), finch_size(_G_H_13, 1), finch_size(_D_frontier_4, 0), finch_size(_D_reached_5, 0))
                _D_frontier_4 = glam_release!(_D_frontier_4, glam_args)
                _D_reached_5 = glam_release!(_D_reached_5, glam_args)
                _hi_28 = glam_release!(_hi_28, glam_args)
                _lo_27 = glam_release!(_lo_27, glam_args)
                _remaining_25 = glam_release!(_remaining_25, glam_args)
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
        _init_arg_36 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_36, D, G, ) = kernel_c0e88f85f0f34701938819ef8ead4c67(D, G, _init_arg_36)
        _init_arg_36 = glam_release!(_init_arg_36, glam_args)
        _changed_34 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_34, D, G, ) = kernel_ddb16b8f0a4b44f9a7f5646485bf31c6(D, G, _changed_34)
        while _changed_34[]
            _changed_34 = glam_release!(_changed_34, glam_args)
            _D_prev_35 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            _changed_34 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_34, D, G, ) = kernel_014492fd1db74260b7352339e6a51bd0(D, G, _D_prev_35, D_new, _changed_34, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _D_prev_35 = glam_release!(_D_prev_35, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_34 = glam_release!(_changed_34, glam_args)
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
