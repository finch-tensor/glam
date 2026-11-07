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

# The transposes the caller provided for this call, keyed by the tensor they
# transpose and then by the perm of its axes, and the provided tensors.
# glam_call fills them around the driver.
const GLAM_TRANSPOSES = IdDict{Any, Dict{Any, Any}}()
const GLAM_PROVIDED = Base.IdSet{Any}()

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
    empty!(GLAM_PROVIDED)
    return nothing
end

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided. The driver binds the result, nothing, to
# the released alias, so releasing it again does nothing.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    tns in GLAM_PROVIDED || glam_release!(tns)
    return nothing
end

glam_release!(::Nothing, ::Tuple) = nothing

# Transposes the caller provided, which the GLAM backend looks up outside of
# Finch kernels. A transpose which was not provided is computed by a copy in
# a Finch kernel instead.

# Register the transposes the caller provided for this call: targets[k] is
# sources[k] with its axes permuted by perms[k], 0-based axes as in GLAM.
function glam_register_transposes!(sources, perms, targets)
    for (A, perm, P) in zip(sources, perms, targets)
        get!(Dict{Any, Any}, GLAM_TRANSPOSES, A)[Tuple(perm)] = P
        push!(GLAM_PROVIDED, P)
    end
    return nothing
end

# Whether the caller provided A with its axes permuted by perm, as a Bool
# scalar.
function glam_has_transpose(A, perm)
    found = haskey(get(GLAM_TRANSPOSES, A, Dict{Any, Any}()), perm)
    return Finch.Tensor(Finch.ElementLevel(false, Bool[found]))
end

# The transpose of A by perm the caller provided.
glam_transpose(A, perm) = GLAM_TRANSPOSES[A][perm]

# Dimension sizes the GLAM backend computes outside of Finch kernels.

# The positions level `level` of A stores per position of the level above
# it, 0-based and the innermost level by default, as a Float64 scalar with
# fill 0.0. This reads only the shape or ptr vector of the level.
function glam_dimension_size(A, level = ndims(A) - 1)
    lvl = A.lvl
    for _ in 1:level
        lvl = lvl.lvl
    end
    return Finch.Tensor(Finch.ElementLevel(0.0, Float64[glam_child_positions(lvl)]))
end

# The positions lvl stores per position of the level above it.
glam_child_positions(lvl::Finch.DenseLevel) = lvl.shape

function glam_child_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
)
    ptr = lvl.ptr
    return (ptr[end] - ptr[1]) / (length(ptr) - 1)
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

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The number of entries row i of the matrix A stores, for each row i, as a
# Dense Float64 vector with fill 0.0. A is Dense over its rows (Python axis
# 0), and its rows are the inner level. A sparse row level reads only its ptr
# vector, so this never walks the edges. It counts the stored entries, so it
# equals the sum of A over each row only when A stores no explicit fills.
function glam_outdegree(A)
    rows = A.lvl
    n = rows.shape
    deg = Vector{Float64}(undef, n)
    glam_row_lengths!(deg, rows.lvl)
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, deg), n))
end

glam_row_lengths!(deg, lvl::Finch.DenseLevel) = fill!(deg, lvl.shape)

function glam_row_lengths!(
    deg, lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel},
)
    ptr = lvl.ptr
    @inbounds for i in eachindex(deg)
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return deg
end

# block kernel 0
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16508 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16509, D, G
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
    Finch.@finch_kernel function kernel_47f0a7934c7140f68071c17686b5bbf1(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#16473 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16474 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#16469, #init_arg#16473, #init_arg#16474, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_6b0ca3650c7c46c99341863e2330a4c0(v0,v1,v2,v3,v4,v5,v6,v7)
        v2[] := 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4[] := finch_size(v0,0)
        v5[] := finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#16483 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16507 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16471, #condition#16507, #delta#16469, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_4f1fbd954d3447199f1678acd42ead85(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v5[] &= Finch.or(isequal(v0[v14,v13],Inf),!((v1[] <= v0[v14,v13])))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16485 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16493 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16516 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16517 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16484, #condition#16493, #delta#16469, #init_arg#16516, #init_arg#16517, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_7a0731e9ce2f47299a218024673a08d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v5,v7,v1,v8,v9,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16471, #active#16510, #bucket#16484, #condition#16492, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_518a4bb8c27b42ef8fc8daa967a572aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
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
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 5
# arguments: #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16489 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16527 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16528 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #condition#16492, #delta#16469, #hi#16488, #init_arg#16527, #init_arg#16528, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_b45624bb7b554486be6c46502ef0efd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v20,v23,v24,v25,v26)
        v10 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v9[v28,v27],Inf)
                    for v29 = 1:v18
                        if !isequal((v9[v28,v27] + v1[v29,v28]),Inf)
                            v10[v29,v27] <<min>>= (v9[v28,v27] + v1[v29,v28])
                        end
                    end
                end
            end
        end
        for v30 = 1:v25
            for v31 = 1:v26
                v2[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v0 .= Inf
        for v32 = 1:v19
            for v33 = 1:v20
                v0[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v33,v32] >= v3[]),(v2[v33,v32] < v4[])),v2[v33,v32],Inf)
            end
        end
        v11 .= 0
        for v34 = 1:v15
            for v35 = 1:v16
                v11[] += !isequal(v0[v35,v34],v9[v35,v34])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13[] := finch_size(v5,0)
        v14[] := finch_size(v5,1)
        return v0,v9,v5,v6,v12,v7,v4,v13,v14,v3,v8,v2,v1
    end
end)

# block kernel 6
# arguments: ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_in_dense#16529 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16510_alt#16526, ##active#16510_in_dense#16529, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #condition#16492, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_20ac56725c53498389b3edf6ad9ae0c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_est#16531 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16510_use_dense#16530 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16510_alt#16526, ##active#16510_use_dense#16530, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_10b84c8f3b0342a882c58ae5c79b385a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min((finch_size(v0,0) * finch_size(v0,1)),(finch_size(v1,0) * finch_size(v1,1)))
        v12[] := (v11[] > (0.1 * (finch_size(v1,0) * finch_size(v1,1))))
        return v0,v12,v2,v3,v1,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_use_dense#16530 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16510_alt#16526, ##active#16510_use_dense#16530, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_933dec63da864d96bdba78e817a7c215(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v11[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf)
            end
        end
        return v2,v3,v1,v0,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 9
# arguments: #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16510_alt#16526, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_583acbd0f75d4d76ba5ac240e71946af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                if !isequal(ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf),Inf)
                    v10[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf)
                end
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: ##active#16510_stored#16532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_use_dense#16530 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16510_alt#16526, ##active#16510_use_dense#16530, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_85ac9853a5f646098f0432df4e1214d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_use_dense#16530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16510_alt#16526, ##active#16510_use_dense#16530, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_58586a8f47f64f74b0440b444d7ff413(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
            end
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 12
# arguments: ##active#16510_use_dense#16530 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_in_dense#16529 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16510_alt#16526, ##active#16510_in_dense#16529, ##active#16510_use_dense#16530, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f1fb3bcb84d449728051983f1cc32dfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_in_dense#16529 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16489 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16510_alt#16526, ##active#16510_in_dense#16529, #D_bucket_prev#16472, #D_reached#16489, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_b1a00307077d4a9aaba7cec782a09604(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 14
# arguments: ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_in_dense#16529 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16489 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16510_alt#16526, ##active#16510_in_dense#16529, #D_bucket_prev#16472, #D_reached#16489, #active#16510, #bucket#16484, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_19861024ca3040ff82d4b5678894ab4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16489 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_in_dense#16529 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16510_alt#16526, ##active#16510_in_dense#16529, #D_bucket#16471, #D_bucket_prev#16472, #active#16510, #bucket#16484, #condition#16492, #delta#16469, #hi#16488, #lo#16487, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_de5ff13abb4a4119a217c2a4356d9c8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27,v28)
        for v29 = 1:v17
            for v30 = 1:v18
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32,v31] >= v2[]),(v0[v32,v31] < v3[])),v0[v32,v31],Inf)
            end
        end
        v13 .= 0
        for v33 = 1:v27
            for v34 = 1:v28
                v13[] += !isequal(v12[v34,v33],v4[v34,v33])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 16
# arguments: ##active#16510_in_dense#16529 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16510_in_alt#16533 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16510_alt#16526, ##active#16510_in_alt#16533, #active#16510, #bucket#16484, #delta#16469, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4f4e045e43d04af78329d8ab34c624c5(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#16510_alt#16526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #active#16510, #bucket#16484, #delta#16469, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_60781bef359f47a1b4385563fba685b8(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 18
# arguments: #bucket#16484 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16485 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#16510, #bucket#16484, #condition#16493, #delta#16469, #start#16470, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_1b9be034cbeb42abacac1efcf74d7632(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v0[] += 1
        v6 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v6[] += Finch.and((v1[v15,v14] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15,v14],Inf))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 19
# arguments: #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16495 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16506 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16480, #G_L#16477, #bucket#16494, #condition#16506, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_788730a239964b9ea25c117862bb1cd4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf),Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf)
                end
            end
        end
        v5 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf),Inf)
                    v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf)
                end
            end
        end
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 20
# arguments: #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16496 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16471, #G_H#16480, #G_L#16477, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_2bc68699208b403886a22044c4cbb7ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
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

# block kernel 21
# arguments: #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16520 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16521 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #bucket#16494, #delta#16469, #hi#16498, #init_arg#16520, #init_arg#16521, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_52e33b5954b6491da531755b813ce582(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v9[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v0,v9,v1,v2,v3,v4,v5,v10,v11,v6,v7,v8
    end
end)

# block kernel 22
# arguments: #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16496 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16535 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16536 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #init_arg#16535, #init_arg#16536, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_50c039111f1c4cf8bf3a74976b1510f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
        v11 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                if !isequal(v0[v31,v30],Inf)
                    for v32 = 1:v19
                        if !isequal((v0[v31,v30] + v1[v32,v31]),Inf)
                            v11[v32,v30] <<min>>= (v0[v31,v30] + v1[v32,v31])
                        end
                    end
                end
            end
        end
        for v33 = 1:v28
            for v34 = 1:v29
                v2[v34,v33] <<min>>= v11[v34,v33]
            end
        end
        v0 .= Inf
        for v35 = 1:v20
            for v36 = 1:v21
                v0[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v36,v35] >= v3[]),(v2[v36,v35] < v4[])),v2[v36,v35],Inf)
            end
        end
        v12 .= 0
        for v37 = 1:v16
            for v38 = 1:v17
                v12[] += !isequal(v0[v38,v37],v5[v38,v37])
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14[] := finch_size(v6,0)
        v15[] := finch_size(v6,1)
        return v0,v5,v7,v1,v6,v8,v13,v9,v4,v14,v15,v3,v10,v2
    end
end)

# block kernel 23
# arguments: ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16537 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16511_alt#16534, ##active#16511_in_dense#16537, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b31d31b54d18448a8a8477f4f20a75b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v13,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 24
# arguments: ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_est#16539 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16511_use_dense#16538 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16511_alt#16534, ##active#16511_use_dense#16538, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d27e7d83690640fcbdd1b121ed8a7441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((finch_size(v0,0) * finch_size(v0,1)),(finch_size(v1,0) * finch_size(v1,1)))
        v13[] := (v12[] > (0.1 * (finch_size(v1,0) * finch_size(v1,1))))
        return v0,v13,v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_use_dense#16538 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16511_alt#16534, ##active#16511_use_dense#16538, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ac1e969f60c540ef878008d1b5dca9d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
            end
        end
        return v2,v3,v1,v0,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16511_alt#16534, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_200eb788cbbe4e14984ffeb175c9a931(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v26 = 1:v12
            for v27 = 1:v13
                if !isequal(ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf),Inf)
                    v11[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
                end
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: ##active#16511_stored#16540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_use_dense#16538 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16511_alt#16534, ##active#16511_use_dense#16538, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c4f9b5fdfd144cad8d3dd3dc748f9ff8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 28
# arguments: ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_use_dense#16538 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16511_alt#16534, ##active#16511_use_dense#16538, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_25c870d16f4544f7b93b852eccb04534(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 29
# arguments: ##active#16511_use_dense#16538 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16537 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16511_alt#16534, ##active#16511_in_dense#16537, ##active#16511_use_dense#16538, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_500baf14f7684f779e9e48b390677542(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16537 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16511_alt#16534, ##active#16511_in_dense#16537, #D_bucket_prev#16472, #D_reached#16499, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_296db4bcdaa345a8b943afff0b90b9b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    v2[v31,v30] := v1[v31,v30]
                end
            end
        end
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v3[v34,v33]),Inf)
                            v13[v34,v32] <<min>>= (v0[v33,v32] + v3[v34,v33])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v13,v6,v3,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16537 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#16511_alt#16534, ##active#16511_in_dense#16537, #D_bucket_prev#16472, #D_reached#16499, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_28f050d26a744ea286887feb6131b5c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    v2[v31,v30] := v1[v31,v30]
                end
            end
        end
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v3[v34,v33]),Inf)
                            v13[v34,v32] <<min>>= (v0[v33,v32] + v3[v34,v33])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v13,v5,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16534 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16537 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16496 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16511_alt#16534, ##active#16511_in_dense#16537, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_ba4397508259415c8d3e34d237276fda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
        for v32 = 1:v18
            for v33 = 1:v19
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        v13 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v13[v35,v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v35,v34] >= v2[]),(v0[v35,v34] < v3[])),v0[v35,v34],Inf)
            end
        end
        v14 .= 0
        for v36 = 1:v30
            for v37 = 1:v31
                v14[] += !isequal(v13[v37,v36],v4[v37,v36])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v5,v6,v13,v4,v7,v8,v9,v10,v15,v11,v3,v2,v12,v0
    end
end)

# block kernel 33
# arguments: ##active#16511_in_dense#16537 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_alt#16541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16511_in_alt#16541, #G_H#16480, #G_L#16477, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_710b5d67f7c640ba9c07e73b1e311d4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16522 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16523 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16471_prev#16512, #D_bucket#16471, #G_H#16480, #G_L#16477, #bucket#16494, #delta#16469, #init_arg#16522, #init_arg#16523, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_3d6888a3a32243b9aa195fa01f61c5ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                v9[v25,v24] <<Finch.initwrite(Inf)>>= v8[v25,v24]
            end
        end
        v10[] := finch_size(v8,0)
        v11[] := finch_size(v8,1)
        return v9,v8,v3,v4,v5,v6,v10,v11,v7,v0
    end
end)

# block kernel 35
# arguments: #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16502 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#16495 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16506 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16518 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16519 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16471_prev#16512, #G_H#16480, #G_L#16477, #active#16513, #bucket#16494, #condition#16506, #delta#16469, #init_arg#16518, #init_arg#16519, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_e1216d03800d4013b18856b2ac6ad2f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
        v9 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v0[v29,v28] + v1[v30,v29]),Inf)
                            v9[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        for v31 = 1:v26
            for v32 = 1:v27
                v2[v32,v31] <<min>>= v9[v32,v31]
            end
        end
        v3[] += 1
        v10 .= 0
        for v33 = 1:v18
            for v34 = 1:v19
                v10[] += Finch.and((v2[v34,v33] >= (v4[] + (v3[] * v5[]))),!isequal(v2[v34,v33],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12[] := finch_size(v0,0)
        v13[] := finch_size(v0,1)
        return v6,v1,v7,v8,v3,v11,v5,v12,v13,v4,v2
    end
end)

# block kernel 36
# arguments: #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16506 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16551 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16552 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16471_prev#16512, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16506, #delta#16469, #init_arg#16551, #init_arg#16552, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_7d7bb228d3ad44a6bfccfc523c26a39d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v0,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 37
# arguments: ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16506 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_in_dense#16553 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_in_dense#16553, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16506, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ba84375e0bbd41d29a859acebf7ca289(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := true
        return v0,v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 38
# arguments: #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16496 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_7379c6adafe74c28bce289d4eeef6078(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v29,v30)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v32,v31] >= v10[]),(v3[v32,v31] < v11[])),v3[v32,v31],Inf)
            end
        end
        v13 .= 0
        for v33 = 1:v29
            for v34 = 1:v30
                v13[] += !isequal(v12[v34,v33],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v12,v6,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 39
# arguments: #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#16496 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16543 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16544 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #init_arg#16543, #init_arg#16544, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_870c7ef6eab54ab28a1a380c8ca0169a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v35,v36,v37,v38)
        v14 .= Inf
        for v39 = 1:v35
            for v40 = 1:v36
                if !isequal(v13[v40,v39],Inf)
                    for v41 = 1:v22
                        if !isequal((v13[v40,v39] + v1[v41,v40]),Inf)
                            v14[v41,v39] <<min>>= (v13[v40,v39] + v1[v41,v40])
                        end
                    end
                end
            end
        end
        for v42 = 1:v37
            for v43 = 1:v38
                v2[v43,v42] <<min>>= v14[v43,v42]
            end
        end
        v0 .= Inf
        for v44 = 1:v23
            for v45 = 1:v24
                v0[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v45,v44] >= v3[]),(v2[v45,v44] < v4[])),v2[v45,v44],Inf)
            end
        end
        v15 .= 0
        for v46 = 1:v19
            for v47 = 1:v20
                v15[] += !isequal(v0[v47,v46],v13[v47,v46])
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17[] := finch_size(v5,0)
        v18[] := finch_size(v5,1)
        return v6,v7,v0,v13,v8,v1,v5,v9,v10,v16,v11,v4,v17,v18,v3,v12,v2
    end
end)

# block kernel 40
# arguments: ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_in_dense#16545, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_de484ef757e04cf090b81802ae47d479(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 41
# arguments: ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_est#16547 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16511_use_dense#16546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_use_dense#16546, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_77e9c53e15024388b3eae1d8d40354c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((finch_size(v0,0) * finch_size(v0,1)),(finch_size(v1,0) * finch_size(v1,1)))
        v16[] := (v15[] > (0.1 * (finch_size(v1,0) * finch_size(v1,1))))
        return v2,v0,v16,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 42
# arguments: #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_use_dense#16546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_use_dense#16546, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_cedc17235af24d93bdfcaedac6e8dfee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
            end
        end
        return v2,v3,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c9a5773f1a244d36bf716f8157a5770f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v35 = 1:v15
            for v36 = 1:v16
                if !isequal(ifelse(!isequal(v0[v36,v35],v1[v36,v35]),v1[v36,v35],Inf),Inf)
                    v14[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v36,v35],v1[v36,v35]),v1[v36,v35],Inf)
                end
            end
        end
        return v2,v14,v3,v1,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 44
# arguments: ##active#16511_stored#16548 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_use_dense#16546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_use_dense#16546, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aadf74e55119492691dc2594aea38486(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 45
# arguments: ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_use_dense#16546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_use_dense#16546, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_dfdb249de6ae4687a4f432d045df1f7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                v15[v37,v36] <<Finch.initwrite(Inf)>>= v0[v37,v36]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: ##active#16511_use_dense#16546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_in_dense#16545, ##active#16511_use_dense#16546, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b4612b07de37462fa2bd889295a28706(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16545 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_in_dense#16545, ##active#16513_alt#16550, #D_bucket_prev#16472, #D_reached#16499, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_bfa131b4a8d8481982c3a7ff6a40b788(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    v2[v40,v39] := v1[v40,v39]
                end
            end
        end
        v16 .= Inf
        for v41 = 1:v17
            for v42 = 1:v18
                if !isequal(v0[v42,v41],Inf)
                    for v43 = 1:v24
                        if !isequal((v0[v42,v41] + v3[v43,v42]),Inf)
                            v16[v43,v41] <<min>>= (v0[v42,v41] + v3[v43,v42])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v2,v16,v8,v3,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16545 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_in_dense#16545, ##active#16513_alt#16550, #D_bucket_prev#16472, #D_reached#16499, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_48cd8100f3cb460695ae178b31819347(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    v2[v40,v39] := v1[v40,v39]
                end
            end
        end
        v16 .= Inf
        for v41 = 1:v17
            for v42 = 1:v18
                if !isequal(v0[v42,v41],Inf)
                    for v43 = 1:v24
                        if !isequal((v0[v42,v41] + v3[v43,v42]),Inf)
                            v16[v43,v41] <<min>>= (v0[v42,v41] + v3[v43,v42])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v2,v16,v7,v3,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16472 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_dense#16545 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#16496 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_in_dense#16545, ##active#16513_alt#16550, #D_bucket#16471, #D_bucket_prev#16472, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16505, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_fbc5d1400fc34ccca5c05034a8745ec8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v39,v40)
        for v41 = 1:v21
            for v42 = 1:v22
                v0[v42,v41] <<min>>= v1[v42,v41]
            end
        end
        v16 .= Inf
        for v43 = 1:v19
            for v44 = 1:v20
                v16[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v44,v43] >= v2[]),(v0[v44,v43] < v3[])),v0[v44,v43],Inf)
            end
        end
        v17 .= 0
        for v45 = 1:v39
            for v46 = 1:v40
                v17[] += !isequal(v16[v46,v45],v4[v46,v45])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v16,v4,v9,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 50
# arguments: ##active#16511_in_dense#16545 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16511_in_alt#16549 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16511_alt#16542, ##active#16511_in_alt#16549, ##active#16513_alt#16550, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6a266c7b22164e16aa21e57a0057aab7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 51
# arguments: ##active#16511_alt#16542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #hi#16498, #lo#16497, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_7cb5be50ba60499191c1bcb881c5c22b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                v12[v30,v29] <<Finch.initwrite(Inf)>>= v0[v30,v29]
            end
        end
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 52
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#16497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_est#16555 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16513_use_dense#16554 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_use_dense#16554, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c3d88afd898c4086894d9e32bbd9b6ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32,v31] >= v1[]),(v0[v32,v31] < v2[])),v0[v32,v31],Inf)
            end
        end
        v13[] := min((finch_size(v3,0) * finch_size(v3,1)),(finch_size(v4,0) * finch_size(v4,1)))
        v14[] := (v13[] > (0.1 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v3,v14,v12,v6,v7,v8,v4,v9,v10,v11,v0
    end
end)

# block kernel 53
# arguments: ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_use_dense#16554 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_use_dense#16554, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_11fa48f1070a4c2a9eb6cbf34458f08d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29,v28],v1[v29,v28]),v1[v29,v28],Inf)
            end
        end
        return v0,v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 54
# arguments: ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_88785e6830374e8a98ffea96d9cc46bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf),Inf)
                    v10[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
                end
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 55
# arguments: ##active#16513_stored#16556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_use_dense#16554 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_use_dense#16554, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a388978082024c4c9a46db90faff7cc9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 56
# arguments: ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_use_dense#16554 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_use_dense#16554, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d0a7d942039e48eba031617b3537ff59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 57
# arguments: ##active#16513_use_dense#16554 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_in_dense#16553 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_in_dense#16553, ##active#16513_use_dense#16554, #D_bucket#16471, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f5bd54fb7c8d4b71bc927ed97a21be03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_in_dense#16553 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16502 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_in_dense#16553, #D_reached_heavy#16502, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_fa9babd3bc05493ba01363810b716e8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],Inf)
                    v2[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v13
            for v34 = 1:v14
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v0[v34,v33] + v3[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v0[v34,v33] + v3[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v12,v3,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 59
# arguments: ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16471 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_in_dense#16553 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16502 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_in_dense#16553, #D_reached_heavy#16502, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c29e825a7b5648c785534520018f870a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],Inf)
                    v2[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v13
            for v34 = 1:v14
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v0[v34,v33] + v3[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v0[v34,v33] + v3[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#16502 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#16494 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16470 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16471_prev#16512 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_alt#16550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_in_dense#16553 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16480 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16477 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16511 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16513 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#16495 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16506 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16471_prev#16512, ##active#16513_alt#16550, ##active#16513_in_dense#16553, #G_H#16480, #G_L#16477, #active#16511, #active#16513, #bucket#16494, #condition#16506, #delta#16469, #start#16470, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_bcd87f4fe3a84f38be367f302058af22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v16
            for v31 = 1:v17
                v0[v31,v30] <<min>>= v1[v31,v30]
            end
        end
        v2[] += 1
        v12 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                v12[] += Finch.and((v0[v33,v32] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v33,v32],Inf))
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v5,v6,v7,v8,v9,v10,v11,v2,v13,v4,v3,v0
    end
end)

# block kernel 61
# arguments: ##active#16513_in_dense#16553 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16513_in_alt#16557 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16513_in_alt#16557, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0540a052b61549cd96c126e2a5ce29cf(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 62
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16575 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16575, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d3eac92da19f4c90b01da016234f11bb(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16524 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16525 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16514, #init_arg#16524, #init_arg#16525, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a11cbf86dffb41f89a426934c3969bef(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#16559 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16560 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16514, #active#16515, #init_arg#16559, #init_arg#16560, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c27dc30cc0674c1db81a3f4685e5e075(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v4[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v15
            for v21 = 1:v16
                v0[v21,v20] <<min>>= v4[v21,v20]
            end
        end
        v5[] := finch_size(v2,0)
        v6[] := finch_size(v2,1)
        return v3,v2,v5,v6,v0,v1
    end
end)

# block kernel 65
# arguments: ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_in_dense#16561 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16515_alt#16558, ##active#16515_in_dense#16561, #D_prev#16514, #active#16515, #changed#16566, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e194a9b89484604a7022a87460aca96(v0,v1,v2,v3,v4,v5,v6)
        v5[] := true
        v6[] := true
        return v0,v5,v1,v2,v6,v3,v4
    end
end)

# block kernel 66
# arguments: #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_est#16563 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16515_use_dense#16562 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_use_dense#16562, #D_prev#16514, #active#16515, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_7d469b4aebec4f8aae7e5729e44c830a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v5[v21,v20] <<Finch.initwrite(Inf)>>= v0[v21,v20]
            end
        end
        v6[] := min((finch_size(v1,0) * finch_size(v1,1)),(finch_size(v2,0) * finch_size(v2,1)))
        v7[] := (v6[] > (0.1 * (finch_size(v2,0) * finch_size(v2,1))))
        return v5,v1,v7,v0,v2,v3,v4
    end
end)

# block kernel 67
# arguments: #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_use_dense#16562 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_use_dense#16562, #D_prev#16514, #active#16515, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_4bb632bb44a944c6bd273bcede756f57(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v20,v19],v1[v20,v19]),v1[v20,v19],Inf)
            end
        end
        return v2,v3,v4,v0,v6,v1,v5
    end
end)

# block kernel 68
# arguments: #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, #D_prev#16514, #active#16515, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_2bed5ce406a141fdac5ed2a1f3ddc34c(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 69
# arguments: ##active#16515_stored#16564 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_use_dense#16562 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_use_dense#16562, #D_prev#16514, #active#16515, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0909515e5c754befa4bd07be0fc90032(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 70
# arguments: ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_use_dense#16562 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_use_dense#16562, #D_prev#16514, #active#16515, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_2fa2572ee93842e591e113efd567f01c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 71
# arguments: ##active#16515_use_dense#16562 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_in_dense#16561 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_in_dense#16561, ##active#16515_use_dense#16562, #D_prev#16514, #active#16515, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b84b2ec451c945f4816417ba6d747d37(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 72
# arguments: #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_in_dense#16561 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_in_dense#16561, #D_prev#16514, #active#16515, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a1ccc8cb825c4b3a888435f446f869bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 73
# arguments: ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_in_dense#16561 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16514_prev#16567, ##active#16515_alt#16558, ##active#16515_in_dense#16561, #D_prev#16514, #active#16515, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2486b86514e247ee8f45388d0a41bc26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 74
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16514 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_prev#16567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_alt#16558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_in_dense#16561 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16515 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16514_changed#16570 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#16574 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16515_alt#16558, ##active#16515_in_dense#16561, #D_prev#16514, #active#16515, #changed#16566, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_f98222e03186476c89e326741688f4c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v25 = 1:v13
            for v26 = 1:v14
                v0[v26,v25] <<min>>= v1[v26,v25]
            end
        end
        v8 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                v8[] |= !isequal(v2[v28,v27],v3[v28,v27])
            end
        end
        v9 .= false
        for v29 = 1:v11
            for v30 = 1:v12
                v9[] |= !isequal(v0[v30,v29],v2[v30,v29])
            end
        end
        v10[] := Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 75
# arguments: ##active#16515_in_dense#16561 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#16515_in_alt#16565 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16515_in_alt#16565, D
# reuses kernel_0540a052b61549cd96c126e2a5ce29cf

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_16508, _condition_16509, _delta_16469, _start_16470, _init_arg_16473, _init_arg_16474, _D_bucket_16471, _ok_16483, _condition_16507, _bucket_16484, _remaining_16485, _condition_16493, _init_arg_16516, _init_arg_16517, _active_16510, _lo_16487, _hi_16488, _count_16486, _condition_16492, _D_bucket_prev_16472, _D_reached_16489, _init_arg_16527, _init_arg_16528, __active_16510_alt_16526, __active_16510_in_dense_16529, __active_16510_est_16531, __active_16510_use_dense_16530, __active_16510_stored_16532, __active_16510_in_alt_16533, _G_L_16477, _G_H_16480, _bucket_16494, _remaining_16495, _condition_16506, _lo_16497, _hi_16498, _count_16496, _condition_16505, _init_arg_16520, _init_arg_16521, _active_16511, _D_reached_16499, _init_arg_16535, _init_arg_16536, __active_16511_alt_16534, __active_16511_in_dense_16537, __active_16511_est_16539, __active_16511_use_dense_16538, __active_16511_stored_16540, __active_16511_in_alt_16541, __D_bucket_16471_prev_16512, _init_arg_16522, _init_arg_16523, _active_16513, _D_reached_heavy_16502, _init_arg_16518, _init_arg_16519, _init_arg_16551, _init_arg_16552, __active_16513_alt_16550, __active_16513_in_dense_16553, _init_arg_16543, _init_arg_16544, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16511_est_16547, __active_16511_use_dense_16546, __active_16511_stored_16548, __active_16511_in_alt_16549, __active_16513_est_16555, __active_16513_use_dense_16554, __active_16513_stored_16556, __active_16513_in_alt_16557, _changed_16575, _D_prev_16514, _init_arg_16524, _init_arg_16525, _active_16515, D_new, _init_arg_16559, _init_arg_16560, __active_16515_alt_16558, __active_16515_in_dense_16561, _changed_16566, __D_prev_16514_prev_16567, __active_16515_est_16563, __active_16515_use_dense_16562, __active_16515_stored_16564, __D_prev_16514_changed_16570, _D_changed_16574, __active_16515_in_alt_16565
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_16508 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16509, D, G, ) = kernel_47f0a7934c7140f68071c17686b5bbf1(S, G, D, _ok_16508, _condition_16509, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_16508 = glam_release!(_ok_16508, glam_args)
    if _condition_16509[]
        _condition_16509 = glam_release!(_condition_16509, glam_args)
        _delta_16469 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16470 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_16473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_16474 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_16469, _init_arg_16473, _init_arg_16474, _start_16470, D, G, ) = kernel_6b0ca3650c7c46c99341863e2330a4c0(D, G, _delta_16469, _start_16470, _init_arg_16473, _init_arg_16474, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_16471 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16473[]) * Int(_init_arg_16474[]))), Int(_init_arg_16474[])), Int(_init_arg_16473[])))
        _init_arg_16473 = glam_release!(_init_arg_16473, glam_args)
        _init_arg_16474 = glam_release!(_init_arg_16474, glam_args)
        _ok_16483 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16507 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_16471, _condition_16507, _delta_16469, _start_16470, D, G, ) = kernel_4f1fbd954d3447199f1678acd42ead85(G, _delta_16469, _D_bucket_16471, _start_16470, D, _ok_16483, _condition_16507, finch_size(G, 0), finch_size(G, 1))
        _ok_16483 = glam_release!(_ok_16483, glam_args)
        if _condition_16507[]
            _condition_16507 = glam_release!(_condition_16507, glam_args)
            _bucket_16484 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16485 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_16516 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_16517 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_16484, _condition_16493, _delta_16469, _init_arg_16516, _init_arg_16517, _start_16470, D, G, ) = kernel_7a0731e9ce2f47299a218024673a08d8(_D_bucket_16471, _delta_16469, _start_16470, D, G, _bucket_16484, _remaining_16485, _condition_16493, _init_arg_16516, _init_arg_16517)
            _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
            _remaining_16485 = glam_release!(_remaining_16485, glam_args)
            _active_16510 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16516[]) * Int(_init_arg_16517[]))), Int(_init_arg_16517[])), Int(_init_arg_16516[])))
            _init_arg_16516 = glam_release!(_init_arg_16516, glam_args)
            _init_arg_16517 = glam_release!(_init_arg_16517, glam_args)
            while _condition_16493[]
                _condition_16493 = glam_release!(_condition_16493, glam_args)
                _lo_16487 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16488 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_16486 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16471, _active_16510, _bucket_16484, _condition_16492, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_518a4bb8c27b42ef8fc8daa967a572aa(_start_16470, _bucket_16484, _delta_16469, D, _active_16510, G, _lo_16487, _hi_16488, _D_bucket_16471, _count_16486, _condition_16492, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                _count_16486 = glam_release!(_count_16486, glam_args)
                while _condition_16492[]
                    _condition_16492 = glam_release!(_condition_16492, glam_args)
                    _D_bucket_prev_16472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), ))
                    _D_reached_16489 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), ))
                    _count_16486 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16527 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_16528 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_bucket_prev_16472, _D_bucket_16471 = _D_bucket_16471, _D_bucket_prev_16472
                    (_D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _condition_16492, _delta_16469, _hi_16488, _init_arg_16527, _init_arg_16528, _lo_16487, _start_16470, D, G, ) = kernel_b45624bb7b554486be6c46502ef0efd7(_D_bucket_16471, G, D, _lo_16487, _hi_16488, _active_16510, _bucket_16484, _delta_16469, _start_16470, _D_bucket_prev_16472, _D_reached_16489, _count_16486, _condition_16492, _init_arg_16527, _init_arg_16528, finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), finch_size(_D_reached_16489, 0), finch_size(_D_reached_16489, 1))
                    _D_reached_16489 = glam_release!(_D_reached_16489, glam_args)
                    _count_16486 = glam_release!(_count_16486, glam_args)
                    __active_16510_alt_16526 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16527[]) * Int(_init_arg_16528[]))), Int(_init_arg_16528[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16527[]) + 1)), zeros(Bool, Int(_init_arg_16527[]) * Int(_init_arg_16528[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16527[])))
                    _init_arg_16527 = glam_release!(_init_arg_16527, glam_args)
                    _init_arg_16528 = glam_release!(_init_arg_16528, glam_args)
                    __active_16510_in_dense_16529 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16510_alt_16526, __active_16510_in_dense_16529, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _condition_16492, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_20ac56725c53498389b3edf6ad9ae0c9(__active_16510_alt_16526, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _condition_16492, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, __active_16510_in_dense_16529)
                    while _condition_16492[]
                        _condition_16492 = glam_release!(_condition_16492, glam_args)
                        __active_16510_est_16531 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_16510_use_dense_16530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16510_alt_16526, __active_16510_use_dense_16530, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_10b84c8f3b0342a882c58ae5c79b385a(__active_16510_alt_16526, _active_16510, _D_bucket_16471, _D_bucket_prev_16472, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, __active_16510_est_16531, __active_16510_use_dense_16530)
                        __active_16510_est_16531 = glam_release!(__active_16510_est_16531, glam_args)
                        __active_16510_in_dense_16529 = glam_release!(__active_16510_in_dense_16529, glam_args)
                        if __active_16510_use_dense_16530[]
                            _active_16510 = glam_release!(_active_16510, glam_args)
                            _active_16510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), ))
                            (__active_16510_alt_16526, __active_16510_use_dense_16530, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_933dec63da864d96bdba78e817a7c215(_D_bucket_prev_16472, _D_bucket_16471, __active_16510_alt_16526, __active_16510_use_dense_16530, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, _active_16510, finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1))
                        else
                            __active_16510_alt_16526 = glam_release!(__active_16510_alt_16526, glam_args)
                            __active_16510_alt_16526 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), ))
                            (__active_16510_alt_16526, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_583acbd0f75d4d76ba5ac240e71946af(_D_bucket_prev_16472, _D_bucket_16471, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, __active_16510_alt_16526, finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1))
                            __active_16510_use_dense_16530 = glam_release!(__active_16510_use_dense_16530, glam_args)
                            __active_16510_stored_16532 = glam_dimension_size(__active_16510_alt_16526, 1)
                            __active_16510_use_dense_16530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16510_alt_16526, __active_16510_use_dense_16530, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_85ac9853a5f646098f0432df4e1214d0(__active_16510_stored_16532, __active_16510_alt_16526, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, __active_16510_use_dense_16530)
                            __active_16510_stored_16532 = glam_release!(__active_16510_stored_16532, glam_args)
                            if __active_16510_use_dense_16530[]
                                _active_16510 = glam_release!(_active_16510, glam_args)
                                _active_16510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16510_alt_16526, 0), finch_size(__active_16510_alt_16526, 1), ))
                                (__active_16510_alt_16526, __active_16510_use_dense_16530, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_58586a8f47f64f74b0440b444d7ff413(__active_16510_alt_16526, __active_16510_use_dense_16530, _D_bucket_16471, _D_bucket_prev_16472, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, _active_16510, finch_size(__active_16510_alt_16526, 0), finch_size(__active_16510_alt_16526, 1))
                            end
                        end
                        __active_16510_in_dense_16529 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16510_alt_16526, __active_16510_in_dense_16529, __active_16510_use_dense_16530, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_f1fb3bcb84d449728051983f1cc32dfa(__active_16510_use_dense_16530, __active_16510_alt_16526, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, __active_16510_in_dense_16529)
                        if __active_16510_use_dense_16530[]
                            __active_16510_use_dense_16530 = glam_release!(__active_16510_use_dense_16530, glam_args)
                            _D_reached_16489 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16510, 0), finch_size(G, 1), ))
                            (__active_16510_alt_16526, __active_16510_in_dense_16529, _D_bucket_prev_16472, _D_reached_16489, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_b1a00307077d4a9aaba7cec782a09604(_active_16510, _D_bucket_16471, _D_bucket_prev_16472, G, __active_16510_alt_16526, __active_16510_in_dense_16529, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, _D_reached_16489, finch_size(_active_16510, 0), finch_size(_active_16510, 1), finch_size(G, 1))
                            _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                        else
                            __active_16510_use_dense_16530 = glam_release!(__active_16510_use_dense_16530, glam_args)
                            _D_reached_16489 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16510_alt_16526, 0), finch_size(G, 1), ))
                            (__active_16510_alt_16526, __active_16510_in_dense_16529, _D_bucket_prev_16472, _D_reached_16489, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_19861024ca3040ff82d4b5678894ab4d(__active_16510_alt_16526, _D_bucket_16471, _D_bucket_prev_16472, G, __active_16510_in_dense_16529, _active_16510, _bucket_16484, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, _D_reached_16489, finch_size(__active_16510_alt_16526, 0), finch_size(__active_16510_alt_16526, 1), finch_size(G, 1))
                            _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                        end
                        _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_16486 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16510_alt_16526, __active_16510_in_dense_16529, _D_bucket_16471, _D_bucket_prev_16472, _active_16510, _bucket_16484, _condition_16492, _delta_16469, _hi_16488, _lo_16487, _start_16470, D, G, ) = kernel_de5ff13abb4a4119a217c2a4356d9c8f(D, _D_reached_16489, _lo_16487, _hi_16488, _D_bucket_prev_16472, __active_16510_alt_16526, __active_16510_in_dense_16529, _active_16510, _bucket_16484, _delta_16469, _start_16470, G, _D_bucket_16471, _count_16486, _condition_16492, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16489, 0), finch_size(_D_reached_16489, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                        _D_reached_16489 = glam_release!(_D_reached_16489, glam_args)
                        _count_16486 = glam_release!(_count_16486, glam_args)
                    end
                    _condition_16492 = glam_release!(_condition_16492, glam_args)
                    __active_16510_in_alt_16533 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16510_alt_16526, __active_16510_in_alt_16533, _active_16510, _bucket_16484, _delta_16469, _start_16470, D, G, ) = kernel_4f4e045e43d04af78329d8ab34c624c5(__active_16510_in_dense_16529, __active_16510_alt_16526, _active_16510, _bucket_16484, _delta_16469, _start_16470, D, G, __active_16510_in_alt_16533)
                    __active_16510_in_dense_16529 = glam_release!(__active_16510_in_dense_16529, glam_args)
                    _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                    _D_bucket_prev_16472 = glam_release!(_D_bucket_prev_16472, glam_args)
                    _hi_16488 = glam_release!(_hi_16488, glam_args)
                    _lo_16487 = glam_release!(_lo_16487, glam_args)
                    if __active_16510_in_alt_16533[]
                        __active_16510_in_alt_16533 = glam_release!(__active_16510_in_alt_16533, glam_args)
                        _active_16510 = glam_release!(_active_16510, glam_args)
                        _active_16510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16510_alt_16526, 0), finch_size(__active_16510_alt_16526, 1), ))
                        (_active_16510, _bucket_16484, _delta_16469, _start_16470, D, G, ) = kernel_60781bef359f47a1b4385563fba685b8(__active_16510_alt_16526, _bucket_16484, _delta_16469, _start_16470, D, G, _active_16510, finch_size(__active_16510_alt_16526, 0), finch_size(__active_16510_alt_16526, 1))
                        __active_16510_alt_16526 = glam_release!(__active_16510_alt_16526, glam_args)
                    else
                        __active_16510_in_alt_16533 = glam_release!(__active_16510_in_alt_16533, glam_args)
                        __active_16510_alt_16526 = glam_release!(__active_16510_alt_16526, glam_args)
                    end
                    break
                end
                _condition_16492 = glam_release!(_condition_16492, glam_args)
                _remaining_16485 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_16510, _bucket_16484, _condition_16493, _delta_16469, _start_16470, D, G, ) = kernel_1b9be034cbeb42abacac1efcf74d7632(_bucket_16484, D, _start_16470, _delta_16469, _active_16510, G, _remaining_16485, _condition_16493, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                _hi_16488 = glam_release!(_hi_16488, glam_args)
                _lo_16487 = glam_release!(_lo_16487, glam_args)
                _remaining_16485 = glam_release!(_remaining_16485, glam_args)
            end
            _condition_16493 = glam_release!(_condition_16493, glam_args)
            _active_16510 = glam_release!(_active_16510, glam_args)
            _bucket_16484 = glam_release!(_bucket_16484, glam_args)
            _delta_16469 = glam_release!(_delta_16469, glam_args)
            _start_16470 = glam_release!(_start_16470, glam_args)
        else
            _condition_16507 = glam_release!(_condition_16507, glam_args)
            _G_L_16477 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16480 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16494 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_16495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_16506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16480, _G_L_16477, _bucket_16494, _condition_16506, _delta_16469, _start_16470, D, ) = kernel_788730a239964b9ea25c117862bb1cd4(_delta_16469, G, _start_16470, D, _G_L_16477, _G_H_16480, _bucket_16494, _remaining_16495, _condition_16506, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
            _remaining_16495 = glam_release!(_remaining_16495, glam_args)
            while _condition_16506[]
                _condition_16506 = glam_release!(_condition_16506, glam_args)
                _lo_16497 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16498 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_16496 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16471, _G_H_16480, _G_L_16477, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_2bc68699208b403886a22044c4cbb7ac(_start_16470, _bucket_16494, _delta_16469, D, _G_H_16480, _G_L_16477, _lo_16497, _hi_16498, _D_bucket_16471, _count_16496, _condition_16505, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                _count_16496 = glam_release!(_count_16496, glam_args)
                while _condition_16505[]
                    _condition_16505 = glam_release!(_condition_16505, glam_args)
                    _D_bucket_prev_16472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), ))
                    _init_arg_16520 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_16521 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _init_arg_16520, _init_arg_16521, _lo_16497, _start_16470, D, ) = kernel_52e33b5954b6491da531755b813ce582(_D_bucket_16471, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _D_bucket_prev_16472, _init_arg_16520, _init_arg_16521, finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                    _active_16511 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16520[]) * Int(_init_arg_16521[]))), Int(_init_arg_16521[])), Int(_init_arg_16520[])))
                    _init_arg_16520 = glam_release!(_init_arg_16520, glam_args)
                    _init_arg_16521 = glam_release!(_init_arg_16521, glam_args)
                    _D_reached_16499 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), ))
                    _count_16496 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16535 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_16536 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _init_arg_16535, _init_arg_16536, _lo_16497, _start_16470, D, ) = kernel_50c039111f1c4cf8bf3a74976b1510f6(_D_bucket_16471, _G_L_16477, D, _lo_16497, _hi_16498, _D_bucket_prev_16472, _active_16511, _G_H_16480, _bucket_16494, _delta_16469, _start_16470, _D_reached_16499, _count_16496, _condition_16505, _init_arg_16535, _init_arg_16536, finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), finch_size(_G_L_16477, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16499, 0), finch_size(_D_reached_16499, 1))
                    _D_reached_16499 = glam_release!(_D_reached_16499, glam_args)
                    _count_16496 = glam_release!(_count_16496, glam_args)
                    __active_16511_alt_16534 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16535[]) * Int(_init_arg_16536[]))), Int(_init_arg_16536[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16535[]) + 1)), zeros(Bool, Int(_init_arg_16535[]) * Int(_init_arg_16536[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16535[])))
                    _init_arg_16535 = glam_release!(_init_arg_16535, glam_args)
                    _init_arg_16536 = glam_release!(_init_arg_16536, glam_args)
                    __active_16511_in_dense_16537 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16511_alt_16534, __active_16511_in_dense_16537, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_b31d31b54d18448a8a8477f4f20a75b9(__active_16511_alt_16534, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_in_dense_16537)
                    while _condition_16505[]
                        _condition_16505 = glam_release!(_condition_16505, glam_args)
                        __active_16511_est_16539 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_16511_use_dense_16538 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16511_alt_16534, __active_16511_use_dense_16538, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_d27e7d83690640fcbdd1b121ed8a7441(__active_16511_alt_16534, _active_16511, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_est_16539, __active_16511_use_dense_16538)
                        __active_16511_est_16539 = glam_release!(__active_16511_est_16539, glam_args)
                        __active_16511_in_dense_16537 = glam_release!(__active_16511_in_dense_16537, glam_args)
                        if __active_16511_use_dense_16538[]
                            _active_16511 = glam_release!(_active_16511, glam_args)
                            _active_16511 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), ))
                            (__active_16511_alt_16534, __active_16511_use_dense_16538, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_ac1e969f60c540ef878008d1b5dca9d6(_D_bucket_prev_16472, _D_bucket_16471, __active_16511_alt_16534, __active_16511_use_dense_16538, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _active_16511, finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1))
                        else
                            __active_16511_alt_16534 = glam_release!(__active_16511_alt_16534, glam_args)
                            __active_16511_alt_16534 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), ))
                            (__active_16511_alt_16534, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_200eb788cbbe4e14984ffeb175c9a931(_D_bucket_prev_16472, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_alt_16534, finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1))
                            __active_16511_use_dense_16538 = glam_release!(__active_16511_use_dense_16538, glam_args)
                            __active_16511_stored_16540 = glam_dimension_size(__active_16511_alt_16534, 1)
                            __active_16511_use_dense_16538 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16511_alt_16534, __active_16511_use_dense_16538, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_c4f9b5fdfd144cad8d3dd3dc748f9ff8(__active_16511_stored_16540, __active_16511_alt_16534, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_use_dense_16538)
                            __active_16511_stored_16540 = glam_release!(__active_16511_stored_16540, glam_args)
                            if __active_16511_use_dense_16538[]
                                _active_16511 = glam_release!(_active_16511, glam_args)
                                _active_16511 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16511_alt_16534, 0), finch_size(__active_16511_alt_16534, 1), ))
                                (__active_16511_alt_16534, __active_16511_use_dense_16538, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_25c870d16f4544f7b93b852eccb04534(__active_16511_alt_16534, __active_16511_use_dense_16538, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _active_16511, finch_size(__active_16511_alt_16534, 0), finch_size(__active_16511_alt_16534, 1))
                            end
                        end
                        __active_16511_in_dense_16537 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16511_alt_16534, __active_16511_in_dense_16537, __active_16511_use_dense_16538, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_500baf14f7684f779e9e48b390677542(__active_16511_use_dense_16538, __active_16511_alt_16534, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_in_dense_16537)
                        if __active_16511_use_dense_16538[]
                            __active_16511_use_dense_16538 = glam_release!(__active_16511_use_dense_16538, glam_args)
                            _D_reached_16499 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16511, 0), finch_size(_G_L_16477, 1), ))
                            (__active_16511_alt_16534, __active_16511_in_dense_16537, _D_bucket_prev_16472, _D_reached_16499, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_296db4bcdaa345a8b943afff0b90b9b4(_active_16511, _D_bucket_16471, _D_bucket_prev_16472, _G_L_16477, __active_16511_alt_16534, __active_16511_in_dense_16537, _G_H_16480, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _D_reached_16499, finch_size(_active_16511, 0), finch_size(_active_16511, 1), finch_size(_G_L_16477, 1))
                            _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                        else
                            __active_16511_use_dense_16538 = glam_release!(__active_16511_use_dense_16538, glam_args)
                            _D_reached_16499 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16511_alt_16534, 0), finch_size(_G_L_16477, 1), ))
                            (__active_16511_alt_16534, __active_16511_in_dense_16537, _D_bucket_prev_16472, _D_reached_16499, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_28f050d26a744ea286887feb6131b5c8(__active_16511_alt_16534, _D_bucket_16471, _D_bucket_prev_16472, _G_L_16477, __active_16511_in_dense_16537, _G_H_16480, _active_16511, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _D_reached_16499, finch_size(__active_16511_alt_16534, 0), finch_size(__active_16511_alt_16534, 1), finch_size(_G_L_16477, 1))
                            _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                        end
                        _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_16496 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16511_alt_16534, __active_16511_in_dense_16537, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_ba4397508259415c8d3e34d237276fda(D, _D_reached_16499, _lo_16497, _hi_16498, _D_bucket_prev_16472, __active_16511_alt_16534, __active_16511_in_dense_16537, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _start_16470, _D_bucket_16471, _count_16496, _condition_16505, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16499, 0), finch_size(_D_reached_16499, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                        _D_reached_16499 = glam_release!(_D_reached_16499, glam_args)
                        _count_16496 = glam_release!(_count_16496, glam_args)
                    end
                    _condition_16505 = glam_release!(_condition_16505, glam_args)
                    __active_16511_in_alt_16541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16511_in_alt_16541, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_710b5d67f7c640ba9c07e73b1e311d4f(__active_16511_in_dense_16537, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_in_alt_16541)
                    __active_16511_alt_16534 = glam_release!(__active_16511_alt_16534, glam_args)
                    __active_16511_in_dense_16537 = glam_release!(__active_16511_in_dense_16537, glam_args)
                    _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                    _D_bucket_prev_16472 = glam_release!(_D_bucket_prev_16472, glam_args)
                    _active_16511 = glam_release!(_active_16511, glam_args)
                    if __active_16511_in_alt_16541[]
                        __active_16511_in_alt_16541 = glam_release!(__active_16511_in_alt_16541, glam_args)
                    else
                        __active_16511_in_alt_16541 = glam_release!(__active_16511_in_alt_16541, glam_args)
                    end
                    break
                end
                _condition_16505 = glam_release!(_condition_16505, glam_args)
                _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_16471_prev_16512 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_16522 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_16523 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_16471_prev_16512, _D_bucket_16471, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _init_arg_16522, _init_arg_16523, _start_16470, D, ) = kernel_3d6888a3a32243b9aa195fa01f61c5ee(D, _lo_16497, _hi_16498, _G_H_16480, _G_L_16477, _bucket_16494, _delta_16469, _start_16470, _D_bucket_16471, __D_bucket_16471_prev_16512, _init_arg_16522, _init_arg_16523, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                _hi_16498 = glam_release!(_hi_16498, glam_args)
                _lo_16497 = glam_release!(_lo_16497, glam_args)
                _active_16513 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16522[]) * Int(_init_arg_16523[]))), Int(_init_arg_16523[])), Int(_init_arg_16522[])))
                _init_arg_16522 = glam_release!(_init_arg_16522, glam_args)
                _init_arg_16523 = glam_release!(_init_arg_16523, glam_args)
                _D_reached_heavy_16502 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16471, 0), finch_size(_G_H_16480, 1), ))
                _remaining_16495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_16506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_16518 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_16519 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_16471_prev_16512, _G_H_16480, _G_L_16477, _active_16513, _bucket_16494, _condition_16506, _delta_16469, _init_arg_16518, _init_arg_16519, _start_16470, D, ) = kernel_e1216d03800d4013b18856b2ac6ad2f8(_D_bucket_16471, _G_H_16480, D, _bucket_16494, _start_16470, _delta_16469, __D_bucket_16471_prev_16512, _G_L_16477, _active_16513, _D_reached_heavy_16502, _remaining_16495, _condition_16506, _init_arg_16518, _init_arg_16519, finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), finch_size(_G_H_16480, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_16502, 0), finch_size(_D_reached_heavy_16502, 1))
                _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                _D_reached_heavy_16502 = glam_release!(_D_reached_heavy_16502, glam_args)
                _remaining_16495 = glam_release!(_remaining_16495, glam_args)
                _active_16511 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16518[]) * Int(_init_arg_16519[]))), Int(_init_arg_16519[])), Int(_init_arg_16518[])))
                _init_arg_16518 = glam_release!(_init_arg_16518, glam_args)
                _init_arg_16519 = glam_release!(_init_arg_16519, glam_args)
                _init_arg_16551 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_16552 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_16471_prev_16512, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16506, _delta_16469, _init_arg_16551, _init_arg_16552, _start_16470, D, ) = kernel_7d7bb228d3ad44a6bfccfc523c26a39d(_active_16513, __D_bucket_16471_prev_16512, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _condition_16506, _delta_16469, _start_16470, D, _init_arg_16551, _init_arg_16552)
                __active_16513_alt_16550 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16551[]) * Int(_init_arg_16552[]))), Int(_init_arg_16552[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16551[]) + 1)), zeros(Bool, Int(_init_arg_16551[]) * Int(_init_arg_16552[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16551[])))
                _init_arg_16551 = glam_release!(_init_arg_16551, glam_args)
                _init_arg_16552 = glam_release!(_init_arg_16552, glam_args)
                __active_16513_in_dense_16553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_in_dense_16553, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16506, _delta_16469, _start_16470, D, ) = kernel_ba84375e0bbd41d29a859acebf7ca289(__D_bucket_16471_prev_16512, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16506, _delta_16469, _start_16470, D, __active_16513_in_dense_16553)
                while _condition_16506[]
                    _condition_16506 = glam_release!(_condition_16506, glam_args)
                    _lo_16497 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16498 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_16496 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16471_prev_16512, __active_16513_alt_16550, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_7379c6adafe74c28bce289d4eeef6078(_start_16470, _bucket_16494, _delta_16469, D, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _lo_16497, _hi_16498, _D_bucket_16471, _count_16496, _condition_16505, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                    __active_16513_in_dense_16553 = glam_release!(__active_16513_in_dense_16553, glam_args)
                    _count_16496 = glam_release!(_count_16496, glam_args)
                    while _condition_16505[]
                        _condition_16505 = glam_release!(_condition_16505, glam_args)
                        _D_bucket_prev_16472 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), ))
                        _D_reached_16499 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), ))
                        _count_16496 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_16543 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_16544 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_16472, _D_bucket_16471 = _D_bucket_16471, _D_bucket_prev_16472
                        (__D_bucket_16471_prev_16512, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _init_arg_16543, _init_arg_16544, _lo_16497, _start_16470, D, ) = kernel_870c7ef6eab54ab28a1a380c8ca0169a(_D_bucket_16471, _G_L_16477, D, _lo_16497, _hi_16498, _active_16511, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _G_H_16480, _active_16513, _bucket_16494, _delta_16469, _start_16470, _D_bucket_prev_16472, _D_reached_16499, _count_16496, _condition_16505, _init_arg_16543, _init_arg_16544, finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1), finch_size(_G_L_16477, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), finch_size(_D_reached_16499, 0), finch_size(_D_reached_16499, 1))
                        _D_reached_16499 = glam_release!(_D_reached_16499, glam_args)
                        _count_16496 = glam_release!(_count_16496, glam_args)
                        __active_16511_alt_16542 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16543[]) * Int(_init_arg_16544[]))), Int(_init_arg_16544[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16543[]) + 1)), zeros(Bool, Int(_init_arg_16543[]) * Int(_init_arg_16544[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16543[])))
                        _init_arg_16543 = glam_release!(_init_arg_16543, glam_args)
                        _init_arg_16544 = glam_release!(_init_arg_16544, glam_args)
                        __active_16511_in_dense_16545 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_de484ef757e04cf090b81802ae47d479(__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_in_dense_16545)
                        while _condition_16505[]
                            _condition_16505 = glam_release!(_condition_16505, glam_args)
                            __active_16511_est_16547 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_16511_use_dense_16546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_use_dense_16546, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_77e9c53e15024388b3eae1d8d40354c8(__active_16511_alt_16542, _active_16511, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_est_16547, __active_16511_use_dense_16546)
                            __active_16511_est_16547 = glam_release!(__active_16511_est_16547, glam_args)
                            __active_16511_in_dense_16545 = glam_release!(__active_16511_in_dense_16545, glam_args)
                            if __active_16511_use_dense_16546[]
                                _active_16511 = glam_release!(_active_16511, glam_args)
                                _active_16511 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), ))
                                (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_use_dense_16546, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_cedc17235af24d93bdfcaedac6e8dfee(_D_bucket_prev_16472, _D_bucket_16471, __D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_use_dense_16546, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _active_16511, finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1))
                            else
                                __active_16511_alt_16542 = glam_release!(__active_16511_alt_16542, glam_args)
                                __active_16511_alt_16542 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1), ))
                                (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_c9a5773f1a244d36bf716f8157a5770f(_D_bucket_prev_16472, _D_bucket_16471, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_alt_16542, finch_size(_D_bucket_prev_16472, 0), finch_size(_D_bucket_prev_16472, 1))
                                __active_16511_use_dense_16546 = glam_release!(__active_16511_use_dense_16546, glam_args)
                                __active_16511_stored_16548 = glam_dimension_size(__active_16511_alt_16542, 1)
                                __active_16511_use_dense_16546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_use_dense_16546, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_aadf74e55119492691dc2594aea38486(__active_16511_stored_16548, __active_16511_alt_16542, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_use_dense_16546)
                                __active_16511_stored_16548 = glam_release!(__active_16511_stored_16548, glam_args)
                                if __active_16511_use_dense_16546[]
                                    _active_16511 = glam_release!(_active_16511, glam_args)
                                    _active_16511 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16511_alt_16542, 0), finch_size(__active_16511_alt_16542, 1), ))
                                    (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_use_dense_16546, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_dfdb249de6ae4687a4f432d045df1f7e(__active_16511_alt_16542, __D_bucket_16471_prev_16512, __active_16511_use_dense_16546, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _active_16511, finch_size(__active_16511_alt_16542, 0), finch_size(__active_16511_alt_16542, 1))
                                end
                            end
                            __active_16511_in_dense_16545 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16511_use_dense_16546, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_b4612b07de37462fa2bd889295a28706(__active_16511_use_dense_16546, __D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_in_dense_16545)
                            if __active_16511_use_dense_16546[]
                                __active_16511_use_dense_16546 = glam_release!(__active_16511_use_dense_16546, glam_args)
                                _D_reached_16499 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16511, 0), finch_size(_G_L_16477, 1), ))
                                (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16513_alt_16550, _D_bucket_prev_16472, _D_reached_16499, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_bfa131b4a8d8481982c3a7ff6a40b788(_active_16511, _D_bucket_16471, _D_bucket_prev_16472, _G_L_16477, __D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16513_alt_16550, _G_H_16480, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _D_reached_16499, finch_size(_active_16511, 0), finch_size(_active_16511, 1), finch_size(_G_L_16477, 1))
                                _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                            else
                                __active_16511_use_dense_16546 = glam_release!(__active_16511_use_dense_16546, glam_args)
                                _D_reached_16499 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16511_alt_16542, 0), finch_size(_G_L_16477, 1), ))
                                (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16513_alt_16550, _D_bucket_prev_16472, _D_reached_16499, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_48cd8100f3cb460695ae178b31819347(__active_16511_alt_16542, _D_bucket_16471, _D_bucket_prev_16472, _G_L_16477, __D_bucket_16471_prev_16512, __active_16511_in_dense_16545, __active_16513_alt_16550, _G_H_16480, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _D_reached_16499, finch_size(__active_16511_alt_16542, 0), finch_size(__active_16511_alt_16542, 1), finch_size(_G_L_16477, 1))
                                _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                            end
                            _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_16496 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16513_alt_16550, _D_bucket_16471, _D_bucket_prev_16472, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16505, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_fbc5d1400fc34ccca5c05034a8745ec8(D, _D_reached_16499, _lo_16497, _hi_16498, _D_bucket_prev_16472, __D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_dense_16545, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, _D_bucket_16471, _count_16496, _condition_16505, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_16499, 0), finch_size(_D_reached_16499, 1), finch_size(_D_bucket_16471, 0), finch_size(_D_bucket_16471, 1))
                            _D_reached_16499 = glam_release!(_D_reached_16499, glam_args)
                            _count_16496 = glam_release!(_count_16496, glam_args)
                        end
                        _condition_16505 = glam_release!(_condition_16505, glam_args)
                        __active_16511_in_alt_16549 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16511_in_alt_16549, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_6a266c7b22164e16aa21e57a0057aab7(__active_16511_in_dense_16545, __D_bucket_16471_prev_16512, __active_16511_alt_16542, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, __active_16511_in_alt_16549)
                        __active_16511_in_dense_16545 = glam_release!(__active_16511_in_dense_16545, glam_args)
                        _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                        _D_bucket_prev_16472 = glam_release!(_D_bucket_prev_16472, glam_args)
                        if __active_16511_in_alt_16549[]
                            __active_16511_in_alt_16549 = glam_release!(__active_16511_in_alt_16549, glam_args)
                            _active_16511 = glam_release!(_active_16511, glam_args)
                            _active_16511 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16511_alt_16542, 0), finch_size(__active_16511_alt_16542, 1), ))
                            (__D_bucket_16471_prev_16512, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, ) = kernel_7cb5be50ba60499191c1bcb881c5c22b(__active_16511_alt_16542, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _G_H_16480, _G_L_16477, _active_16513, _bucket_16494, _delta_16469, _hi_16498, _lo_16497, _start_16470, D, _active_16511, finch_size(__active_16511_alt_16542, 0), finch_size(__active_16511_alt_16542, 1))
                            __active_16511_alt_16542 = glam_release!(__active_16511_alt_16542, glam_args)
                        else
                            __active_16511_in_alt_16549 = glam_release!(__active_16511_in_alt_16549, glam_args)
                            __active_16511_alt_16542 = glam_release!(__active_16511_alt_16542, glam_args)
                        end
                        break
                    end
                    _condition_16505 = glam_release!(_condition_16505, glam_args)
                    _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                    _D_bucket_16471 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __active_16513_est_16555 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __active_16513_use_dense_16554 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_use_dense_16554, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_c3d88afd898c4086894d9e32bbd9b6ae(D, _lo_16497, _hi_16498, __active_16513_alt_16550, _active_16513, __D_bucket_16471_prev_16512, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _start_16470, _D_bucket_16471, __active_16513_est_16555, __active_16513_use_dense_16554, finch_size(D, 0), finch_size(D, 1))
                    __active_16513_est_16555 = glam_release!(__active_16513_est_16555, glam_args)
                    _hi_16498 = glam_release!(_hi_16498, glam_args)
                    _lo_16497 = glam_release!(_lo_16497, glam_args)
                    if __active_16513_use_dense_16554[]
                        _active_16513 = glam_release!(_active_16513, glam_args)
                        _active_16513 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_16471_prev_16512, 0), finch_size(__D_bucket_16471_prev_16512, 1), ))
                        (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_use_dense_16554, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_11fa48f1070a4c2a9eb6cbf34458f08d(__D_bucket_16471_prev_16512, _D_bucket_16471, __active_16513_alt_16550, __active_16513_use_dense_16554, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _start_16470, D, _active_16513, finch_size(__D_bucket_16471_prev_16512, 0), finch_size(__D_bucket_16471_prev_16512, 1))
                    else
                        __active_16513_alt_16550 = glam_release!(__active_16513_alt_16550, glam_args)
                        __active_16513_alt_16550 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_16471_prev_16512, 0), finch_size(__D_bucket_16471_prev_16512, 1), ))
                        (__D_bucket_16471_prev_16512, __active_16513_alt_16550, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_88785e6830374e8a98ffea96d9cc46bb(__D_bucket_16471_prev_16512, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, __active_16513_alt_16550, finch_size(__D_bucket_16471_prev_16512, 0), finch_size(__D_bucket_16471_prev_16512, 1))
                        __active_16513_use_dense_16554 = glam_release!(__active_16513_use_dense_16554, glam_args)
                        __active_16513_stored_16556 = glam_dimension_size(__active_16513_alt_16550, 1)
                        __active_16513_use_dense_16554 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_use_dense_16554, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_a388978082024c4c9a46db90faff7cc9(__active_16513_stored_16556, __active_16513_alt_16550, __D_bucket_16471_prev_16512, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, __active_16513_use_dense_16554)
                        __active_16513_stored_16556 = glam_release!(__active_16513_stored_16556, glam_args)
                        if __active_16513_use_dense_16554[]
                            _active_16513 = glam_release!(_active_16513, glam_args)
                            _active_16513 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16513_alt_16550, 0), finch_size(__active_16513_alt_16550, 1), ))
                            (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_use_dense_16554, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_d0a7d942039e48eba031617b3537ff59(__active_16513_alt_16550, __D_bucket_16471_prev_16512, __active_16513_use_dense_16554, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _start_16470, D, _active_16513, finch_size(__active_16513_alt_16550, 0), finch_size(__active_16513_alt_16550, 1))
                        end
                    end
                    __active_16513_in_dense_16553 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_in_dense_16553, __active_16513_use_dense_16554, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_f5bd54fb7c8d4b71bc927ed97a21be03(__active_16513_use_dense_16554, __D_bucket_16471_prev_16512, __active_16513_alt_16550, _D_bucket_16471, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, __active_16513_in_dense_16553)
                    if __active_16513_use_dense_16554[]
                        __active_16513_use_dense_16554 = glam_release!(__active_16513_use_dense_16554, glam_args)
                        _D_reached_heavy_16502 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16513, 0), finch_size(_G_H_16480, 1), ))
                        (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_in_dense_16553, _D_reached_heavy_16502, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_fa9babd3bc05493ba01363810b716e8b(_active_16513, _D_bucket_16471, __D_bucket_16471_prev_16512, _G_H_16480, __active_16513_alt_16550, __active_16513_in_dense_16553, _G_L_16477, _active_16511, _bucket_16494, _delta_16469, _start_16470, D, _D_reached_heavy_16502, finch_size(_active_16513, 0), finch_size(_active_16513, 1), finch_size(_G_H_16480, 1))
                        _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                    else
                        __active_16513_use_dense_16554 = glam_release!(__active_16513_use_dense_16554, glam_args)
                        _D_reached_heavy_16502 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16513_alt_16550, 0), finch_size(_G_H_16480, 1), ))
                        (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_in_dense_16553, _D_reached_heavy_16502, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, ) = kernel_c29e825a7b5648c785534520018f870a(__active_16513_alt_16550, _D_bucket_16471, __D_bucket_16471_prev_16512, _G_H_16480, __active_16513_in_dense_16553, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _delta_16469, _start_16470, D, _D_reached_heavy_16502, finch_size(__active_16513_alt_16550, 0), finch_size(__active_16513_alt_16550, 1), finch_size(_G_H_16480, 1))
                        _D_bucket_16471 = glam_release!(_D_bucket_16471, glam_args)
                    end
                    _remaining_16495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_16506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_in_dense_16553, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _bucket_16494, _condition_16506, _delta_16469, _start_16470, D, ) = kernel_bcd87f4fe3a84f38be367f302058af22(D, _D_reached_heavy_16502, _bucket_16494, _start_16470, _delta_16469, __D_bucket_16471_prev_16512, __active_16513_alt_16550, __active_16513_in_dense_16553, _G_H_16480, _G_L_16477, _active_16511, _active_16513, _remaining_16495, _condition_16506, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_16502, 0), finch_size(_D_reached_heavy_16502, 1))
                    _D_reached_heavy_16502 = glam_release!(_D_reached_heavy_16502, glam_args)
                    _remaining_16495 = glam_release!(_remaining_16495, glam_args)
                end
                _condition_16506 = glam_release!(_condition_16506, glam_args)
                __active_16513_in_alt_16557 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16513_in_alt_16557, D, ) = kernel_0540a052b61549cd96c126e2a5ce29cf(__active_16513_in_dense_16553, D, __active_16513_in_alt_16557)
                __D_bucket_16471_prev_16512 = glam_release!(__D_bucket_16471_prev_16512, glam_args)
                __active_16513_alt_16550 = glam_release!(__active_16513_alt_16550, glam_args)
                __active_16513_in_dense_16553 = glam_release!(__active_16513_in_dense_16553, glam_args)
                _G_H_16480 = glam_release!(_G_H_16480, glam_args)
                _G_L_16477 = glam_release!(_G_L_16477, glam_args)
                _active_16511 = glam_release!(_active_16511, glam_args)
                _active_16513 = glam_release!(_active_16513, glam_args)
                _bucket_16494 = glam_release!(_bucket_16494, glam_args)
                _delta_16469 = glam_release!(_delta_16469, glam_args)
                _start_16470 = glam_release!(_start_16470, glam_args)
                if __active_16513_in_alt_16557[]
                    __active_16513_in_alt_16557 = glam_release!(__active_16513_in_alt_16557, glam_args)
                else
                    __active_16513_in_alt_16557 = glam_release!(__active_16513_in_alt_16557, glam_args)
                end
                break
            end
            _condition_16506 = glam_release!(_condition_16506, glam_args)
            _G_H_16480 = glam_release!(_G_H_16480, glam_args)
            _G_L_16477 = glam_release!(_G_L_16477, glam_args)
            _bucket_16494 = glam_release!(_bucket_16494, glam_args)
            _delta_16469 = glam_release!(_delta_16469, glam_args)
            _start_16470 = glam_release!(_start_16470, glam_args)
        end
    else
        _condition_16509 = glam_release!(_condition_16509, glam_args)
        _changed_16575 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16575, D, G, ) = kernel_d3eac92da19f4c90b01da016234f11bb(D, G, _changed_16575)
        while _changed_16575[]
            _changed_16575 = glam_release!(_changed_16575, glam_args)
            _D_prev_16514 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_16524 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_16525 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_16514, _init_arg_16524, _init_arg_16525, D, G, ) = kernel_a11cbf86dffb41f89a426934c3969bef(D, G, _D_prev_16514, _init_arg_16524, _init_arg_16525, finch_size(D, 0), finch_size(D, 1))
            _active_16515 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16524[]) * Int(_init_arg_16525[]))), Int(_init_arg_16525[])), Int(_init_arg_16524[])))
            _init_arg_16524 = glam_release!(_init_arg_16524, glam_args)
            _init_arg_16525 = glam_release!(_init_arg_16525, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_16559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_16560 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_16514, _active_16515, _init_arg_16559, _init_arg_16560, D, G, ) = kernel_c27dc30cc0674c1db81a3f4685e5e075(D, G, _active_16515, _D_prev_16514, D_new, _init_arg_16559, _init_arg_16560, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            __active_16515_alt_16558 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16559[]) * Int(_init_arg_16560[]))), Int(_init_arg_16560[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_16559[]) + 1)), zeros(Bool, Int(_init_arg_16559[]) * Int(_init_arg_16560[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_16559[])))
            _init_arg_16559 = glam_release!(_init_arg_16559, glam_args)
            _init_arg_16560 = glam_release!(_init_arg_16560, glam_args)
            __active_16515_in_dense_16561 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16515_alt_16558, __active_16515_in_dense_16561, _D_prev_16514, _active_16515, _changed_16566, D, G, ) = kernel_5e194a9b89484604a7022a87460aca96(__active_16515_alt_16558, _D_prev_16514, _active_16515, D, G, __active_16515_in_dense_16561, _changed_16566)
            while _changed_16566[]
                _changed_16566 = glam_release!(_changed_16566, glam_args)
                __D_prev_16514_prev_16567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1), ))
                __active_16515_est_16563 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __active_16515_use_dense_16562 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_use_dense_16562, _D_prev_16514, _active_16515, D, G, ) = kernel_7d469b4aebec4f8aae7e5729e44c830a(_D_prev_16514, __active_16515_alt_16558, _active_16515, D, G, __D_prev_16514_prev_16567, __active_16515_est_16563, __active_16515_use_dense_16562, finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1))
                __active_16515_est_16563 = glam_release!(__active_16515_est_16563, glam_args)
                __active_16515_in_dense_16561 = glam_release!(__active_16515_in_dense_16561, glam_args)
                if __active_16515_use_dense_16562[]
                    _active_16515 = glam_release!(_active_16515, glam_args)
                    _active_16515 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1), ))
                    (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_use_dense_16562, _D_prev_16514, _active_16515, D, G, ) = kernel_4bb632bb44a944c6bd273bcede756f57(_D_prev_16514, D, __D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_use_dense_16562, G, _active_16515, finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1))
                else
                    __active_16515_alt_16558 = glam_release!(__active_16515_alt_16558, glam_args)
                    __active_16515_alt_16558 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1), ))
                    (__D_prev_16514_prev_16567, __active_16515_alt_16558, _D_prev_16514, _active_16515, D, G, ) = kernel_2bed5ce406a141fdac5ed2a1f3ddc34c(_D_prev_16514, D, __D_prev_16514_prev_16567, _active_16515, G, __active_16515_alt_16558, finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1))
                    __active_16515_use_dense_16562 = glam_release!(__active_16515_use_dense_16562, glam_args)
                    __active_16515_stored_16564 = glam_dimension_size(__active_16515_alt_16558, 1)
                    __active_16515_use_dense_16562 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_use_dense_16562, _D_prev_16514, _active_16515, D, G, ) = kernel_0909515e5c754befa4bd07be0fc90032(__active_16515_stored_16564, __active_16515_alt_16558, __D_prev_16514_prev_16567, _D_prev_16514, _active_16515, D, G, __active_16515_use_dense_16562)
                    __active_16515_stored_16564 = glam_release!(__active_16515_stored_16564, glam_args)
                    if __active_16515_use_dense_16562[]
                        _active_16515 = glam_release!(_active_16515, glam_args)
                        _active_16515 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16515_alt_16558, 0), finch_size(__active_16515_alt_16558, 1), ))
                        (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_use_dense_16562, _D_prev_16514, _active_16515, D, G, ) = kernel_2fa2572ee93842e591e113efd567f01c(__active_16515_alt_16558, __D_prev_16514_prev_16567, __active_16515_use_dense_16562, _D_prev_16514, D, G, _active_16515, finch_size(__active_16515_alt_16558, 0), finch_size(__active_16515_alt_16558, 1))
                    end
                end
                __active_16515_in_dense_16561 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_in_dense_16561, __active_16515_use_dense_16562, _D_prev_16514, _active_16515, D, G, ) = kernel_b84b2ec451c945f4816417ba6d747d37(__active_16515_use_dense_16562, __D_prev_16514_prev_16567, __active_16515_alt_16558, _D_prev_16514, _active_16515, D, G, __active_16515_in_dense_16561)
                if __active_16515_use_dense_16562[]
                    __active_16515_use_dense_16562 = glam_release!(__active_16515_use_dense_16562, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_16515, 0), finch_size(G, 1), ))
                    (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_in_dense_16561, _D_prev_16514, _active_16515, D, D_new, G, ) = kernel_a1ccc8cb825c4b3a888435f446f869bf(_active_16515, D, _D_prev_16514, G, __D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_in_dense_16561, D_new, finch_size(_active_16515, 0), finch_size(_active_16515, 1), finch_size(G, 1))
                else
                    __active_16515_use_dense_16562 = glam_release!(__active_16515_use_dense_16562, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_16515_alt_16558, 0), finch_size(G, 1), ))
                    (__D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_in_dense_16561, _D_prev_16514, _active_16515, D, D_new, G, ) = kernel_2486b86514e247ee8f45388d0a41bc26(__active_16515_alt_16558, D, _D_prev_16514, G, __D_prev_16514_prev_16567, __active_16515_in_dense_16561, _active_16515, D_new, finch_size(__active_16515_alt_16558, 0), finch_size(__active_16515_alt_16558, 1), finch_size(G, 1))
                end
                __D_prev_16514_changed_16570 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_16574 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_16566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16515_alt_16558, __active_16515_in_dense_16561, _D_prev_16514, _active_16515, _changed_16566, D, G, ) = kernel_f98222e03186476c89e326741688f4c2(D, D_new, _D_prev_16514, __D_prev_16514_prev_16567, __active_16515_alt_16558, __active_16515_in_dense_16561, _active_16515, G, __D_prev_16514_changed_16570, _D_changed_16574, _changed_16566, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_16514, 0), finch_size(_D_prev_16514, 1))
                __D_prev_16514_changed_16570 = glam_release!(__D_prev_16514_changed_16570, glam_args)
                __D_prev_16514_prev_16567 = glam_release!(__D_prev_16514_prev_16567, glam_args)
                _D_changed_16574 = glam_release!(_D_changed_16574, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_16566 = glam_release!(_changed_16566, glam_args)
            __active_16515_in_alt_16565 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16515_in_alt_16565, D, ) = kernel_0540a052b61549cd96c126e2a5ce29cf(__active_16515_in_dense_16561, D, __active_16515_in_alt_16565)
            __active_16515_alt_16558 = glam_release!(__active_16515_alt_16558, glam_args)
            __active_16515_in_dense_16561 = glam_release!(__active_16515_in_dense_16561, glam_args)
            _D_prev_16514 = glam_release!(_D_prev_16514, glam_args)
            _active_16515 = glam_release!(_active_16515, glam_args)
            if __active_16515_in_alt_16565[]
                __active_16515_in_alt_16565 = glam_release!(__active_16515_in_alt_16565, glam_args)
            else
                __active_16515_in_alt_16565 = glam_release!(__active_16515_in_alt_16565, glam_args)
            end
            break
        end
        _changed_16575 = glam_release!(_changed_16575, glam_args)
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
