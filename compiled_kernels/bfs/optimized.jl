module Glam_bfs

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#484 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#484, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_cb210c2a0861427e874b81a8e90ff333(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#485 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#485, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_14c61666dfd44214a67b8d4dea4c7bcd(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), fnz_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#487 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#487, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5dffba4fa964bafa1c3224ac9126c7e(v0,v1,v2,v3,v4,v5)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= 1
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 1
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v5,v0,v1,v3,v2
    end
end)

# block kernel 3
# arguments: visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#488 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#491 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#488, #G_degree#491, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_dc0363337a14467b81675902db27a8f4(v0,v1,v2,v3,v4,v5,v7)
        for v13 = 1:v7
            v0[v13] |= (v1[v13] * v2[])
        end
        return v3,v4,v5,v1,v2,v0
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_degree#491 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#488 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_stored#489 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_degree_sum#490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#492 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#493 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#488, #G_degree#491, #push_pull_condition#494, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
    Finch.@finch_kernel function kernel_1960ed3470da473fabad8b77c38766ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= 0.0
        for v18 = 1:v11
            v7[] += ifelse((v0[v18] != false),v1[v18],0.0)
        end
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= min(finch_size(v2,0),finch_size(v3,0))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (min(v4[],finch_size(v5,0)) * min((v7[] / max(min(v4[],finch_size(v5,0)),1)),finch_size(v3,0)))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v8[] <= v9[])
        return v2,v1,v10,v5,v0,v6,v3
    end
end)

# block kernel 5
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#488 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_degree#491 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#483 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#580 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: #G_T#488, #G_degree#491, #frontier#483, G, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.ShortCircuitScalar{false, Bool}()
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_10bf6a0afa284e22b56379635ab78827(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= false
        for v16 = 1:v9
            if (v2[v16] == 0)
                v7 .= false
                for v17 = 1:v8
                    v7[] |= Finch.and(Finch.and(v0[Finch.follow(v17)],v1[v17,v16]),(v2[v16] == 0))
                end
                if !isequal(v7[],false)
                    v6[v16] |= v7[]
                end
            end
        end
        return v1,v3,v6,v4,v5,v2
    end
end)

# block kernel 6
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#488 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#491 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#483 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #G_T#488, #G_degree#491, #frontier#483, G, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_14b520a28103438f87025d0fb082b569(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        v6 .= false
        for v15 = 1:v7
            if (v0[v15] != false)
                for v16 = 1:v9
                    if !isequal(Finch.and(Finch.and(v0[v15],v1[v16,v15]),(v2[v16] == 0)),false)
                        v6[v16] |= Finch.and(Finch.and(v0[v15],v1[v16,v15]),(v2[v16] == 0))
                    end
                end
            end
        end
        return v3,v4,v6,v1,v5,v2
    end
end)

# block kernel 7
# arguments: #frontier#483 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#488 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_degree#491 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), fnz_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#487 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#488, #G_degree#491, #condition#487, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
    Finch.@finch_kernel function kernel_e62e35672ce548ee8a4409625265739a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= false
        for v17 = 1:v9
            if !isequal(v0[v17],false)
                v6[v17] <<Finch.initwrite(false)>>= v0[v17]
            end
        end
        v7 .= 0
        for v18 = 1:v9
            v7[] += v0[v18]
        end
        v1[] += 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v2,v3,v8,v4,v6,v1,v5
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function bfs(G, source)
    local _init_arg_484, frontier, _init_arg_485, visited, level_idx, fnz_count, _condition_487, _G_T_488, _G_degree_491, _frontier_stored_489, _push_pull_degree_sum_490, _push_pull_cost_492, _push_pull_cost_493, _push_pull_condition_494, _frontier_483, _short_circuit_580
    glam_args = (G, source, )
    _init_arg_484 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_484, G, source, ) = kernel_cb210c2a0861427e874b81a8e90ff333(G, source, _init_arg_484)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_484[]))), Int(_init_arg_484[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_484[])), Finch.PlusOneVector(Int64[])))
    _init_arg_484 = glam_release!(_init_arg_484, glam_args)
    _init_arg_485 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_485, G, frontier, ) = kernel_14c61666dfd44214a67b8d4dea4c7bcd(frontier, source, G, _init_arg_485)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_485[]))), Int(_init_arg_485[])))
    _init_arg_485 = glam_release!(_init_arg_485, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    fnz_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_487 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_487, G, frontier, level_idx, visited, ) = kernel_e5dffba4fa964bafa1c3224ac9126c7e(G, frontier, visited, level_idx, fnz_count, _condition_487)
    fnz_count = glam_release!(fnz_count, glam_args)
    _G_T_488 = glam_transpose(G)
    _G_degree_491 = glam_out_degree(G)
    while _condition_487[]
        _condition_487 = glam_release!(_condition_487, glam_args)
        (_G_T_488, _G_degree_491, G, frontier, level_idx, visited, ) = kernel_dc0363337a14467b81675902db27a8f4(visited, frontier, level_idx, _G_T_488, _G_degree_491, G, finch_size(frontier, 0))
        _frontier_stored_489 = glam_stored(frontier)
        _push_pull_degree_sum_490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _push_pull_cost_492 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _push_pull_cost_493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _push_pull_condition_494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_G_T_488, _G_degree_491, _push_pull_condition_494, G, frontier, level_idx, visited, ) = kernel_1960ed3470da473fabad8b77c38766ed(frontier, _G_degree_491, _G_T_488, visited, _frontier_stored_489, G, level_idx, _push_pull_degree_sum_490, _push_pull_cost_492, _push_pull_cost_493, _push_pull_condition_494, finch_size(frontier, 0))
        _frontier_stored_489 = glam_release!(_frontier_stored_489, glam_args)
        _push_pull_cost_492 = glam_release!(_push_pull_cost_492, glam_args)
        _push_pull_cost_493 = glam_release!(_push_pull_cost_493, glam_args)
        _push_pull_degree_sum_490 = glam_release!(_push_pull_degree_sum_490, glam_args)
        if _push_pull_condition_494[]
            _push_pull_condition_494 = glam_release!(_push_pull_condition_494, glam_args)
            _frontier_483 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_G_T_488, 0), ))
            _short_circuit_580 = Finch.ShortCircuitScalar{false, Bool}()
            (_G_T_488, _G_degree_491, _frontier_483, G, level_idx, visited, ) = kernel_10bf6a0afa284e22b56379635ab78827(frontier, _G_T_488, visited, _G_degree_491, G, level_idx, _frontier_483, _short_circuit_580, finch_size(frontier, 0), finch_size(_G_T_488, 0))
            _short_circuit_580 = glam_release!(_short_circuit_580, glam_args)
            frontier = glam_release!(frontier, glam_args)
        else
            _push_pull_condition_494 = glam_release!(_push_pull_condition_494, glam_args)
            _frontier_483 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), ))
            (_G_T_488, _G_degree_491, _frontier_483, G, level_idx, visited, ) = kernel_14b520a28103438f87025d0fb082b569(frontier, G, visited, _G_T_488, _G_degree_491, level_idx, _frontier_483, finch_size(frontier, 0), finch_size(G, 1))
            frontier = glam_release!(frontier, glam_args)
        end
        frontier = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_483, 0), ))
        fnz_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_487 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_G_T_488, _G_degree_491, _condition_487, G, frontier, level_idx, visited, ) = kernel_e62e35672ce548ee8a4409625265739a(_frontier_483, level_idx, _G_T_488, _G_degree_491, G, visited, frontier, fnz_count, _condition_487, finch_size(_frontier_483, 0))
        _frontier_483 = glam_release!(_frontier_483, glam_args)
        fnz_count = glam_release!(fnz_count, glam_args)
    end
    _condition_487 = glam_release!(_condition_487, glam_args)
    return (visited, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
