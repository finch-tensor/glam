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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#18762 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18763, D, G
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
    Finch.@finch_kernel function kernel_ffee4736111f4859b29f664843a114cd(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#18727 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18728 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#18723, #init_arg#18727, #init_arg#18728, #start#18724, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_6a9a45dda13646f3955692b570ff0ec0(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#18737 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18725, #condition#18761, #delta#18723, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_471f1fd27b754495ba54904bf7d8d9ad(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18739 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18747 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18770 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18771 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#18738, #condition#18747, #delta#18723, #init_arg#18770, #init_arg#18771, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_3061b6ac69f54a2d879ed52295f2a0b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18740 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18746 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18725, #active#18764, #bucket#18738, #condition#18746, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_dce5bc751187463ea15a49ece091d43d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18740 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18746 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18781 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18782 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #condition#18746, #delta#18723, #hi#18742, #init_arg#18781, #init_arg#18782, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_4145267fae444d8285c666649783dfe0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v20,v23,v24,v25,v26)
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
# arguments: ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18746 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_in_dense#18783, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #condition#18746, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_858d47c180ee44d98c7cf79429d632e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18740 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18746 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_in_dense#18783, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #condition#18746, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_1342057e1a0b4212a19f1e331e9d0e9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v22,v25,v26,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        for v31 = 1:v25
            for v32 = 1:v26
                if !isequal(v11[v32,v31],Inf)
                    v0[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v25
            for v34 = 1:v26
                if !isequal(v11[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v11[v34,v33] + v2[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v11[v34,v33] + v2[v35,v34])
                        end
                    end
                end
            end
        end
        for v36 = 1:v27
            for v37 = 1:v28
                v3[v37,v36] <<min>>= v12[v37,v36]
            end
        end
        v1 .= Inf
        for v38 = 1:v21
            for v39 = 1:v22
                v1[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v39,v38] >= v4[]),(v3[v39,v38] < v5[])),v3[v39,v38],Inf)
            end
        end
        v13 .= 0
        for v40 = 1:v17
            for v41 = 1:v18
                v13[] += !isequal(v1[v41,v40],v0[v41,v40])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_nnz#18786 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18764_use_dense#18784 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18764_to_sparse#18785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_to_sparse#18785, ##active#18764_use_dense#18784, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_ed5321909da144da92c1b849d9f7cb7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v10 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                v10[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
            end
        end
        v11 .= 0
        for v28 = 1:v24
            for v29 = 1:v25
                v11[] += !isequal(v10[v29,v28],Inf)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_use_dense#18784 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18764_alt#18780, ##active#18764_use_dense#18784, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_863f5daa72d04d7cb0942f18cc5c43ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                if !isequal(v0[v25,v24],Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
                end
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18764_alt#18780, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_8c52452963704b7b8d5ca23ee086631a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 11
# arguments: ##active#18764_stored#18787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_use_dense#18784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_use_dense#18784, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_c204c9ab66fc4cd89c7089878dbc4ba6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_use_dense#18784 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18764_alt#18780, ##active#18764_use_dense#18784, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_d78fb3101862464e9fa97c652d2096f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
            end
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: ##active#18764_use_dense#18784 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_in_dense#18783, ##active#18764_use_dense#18784, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_248ff33386d6431591d9fb221358b765(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18764_alt#18780, ##active#18764_in_dense#18783, #D_bucket_prev#18726, #D_reached#18743, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_51eeb4de22b043b1bb0c39597bd09b40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 15
# arguments: ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18764_alt#18780, ##active#18764_in_dense#18783, #D_bucket_prev#18726, #D_reached#18743, #active#18764, #bucket#18738, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_4744097eba0b497bbdeff586b870dbed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18743 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18740 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18746 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_in_dense#18783, #D_bucket#18725, #D_bucket_prev#18726, #active#18764, #bucket#18738, #condition#18746, #delta#18723, #hi#18742, #lo#18741, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_23faf92becf04629b7b37b328d82f5b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27,v28)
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

# block kernel 17
# arguments: ##active#18764_in_dense#18783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18764_in_alt#18788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18764_alt#18780, ##active#18764_in_alt#18788, #active#18764, #bucket#18738, #delta#18723, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_5486954d40aa4c61be2b2b6bf72cfa61(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 18
# arguments: ##active#18764_alt#18780 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #active#18764, #bucket#18738, #delta#18723, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_21a374ee008b44e2b435af48e8c0a3c2(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 19
# arguments: #bucket#18738 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18764 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18739 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18747 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#18764, #bucket#18738, #condition#18747, #delta#18723, #start#18724, D, G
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
    Finch.@finch_kernel function kernel_cbd147ce895f4a6aa6dd8dde135ae196(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

# block kernel 20
# arguments: #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18749 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#18734, #G_L#18731, #bucket#18748, #condition#18760, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_a37174cca1e843959c6a75fd73857707(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 21
# arguments: #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#18725, #G_H#18734, #G_L#18731, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_924e62e3687b45328be67b723855beb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 22
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#18774 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18775 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #bucket#18748, #delta#18723, #hi#18752, #init_arg#18774, #init_arg#18775, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_9024fe8cf4b34523b084b613e5fe6702(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 23
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18790 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18791 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #init_arg#18790, #init_arg#18791, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_8a68d30f39b5455f8932eff3eddcc2ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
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
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v15,v3,v10,v2
    end
end)

# block kernel 24
# arguments: ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_alt#18789, ##active#18765_in_dense#18792, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_53d9da5dec1744b29bec95212e4fd0c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_alt#18789, ##active#18765_in_dense#18792, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v28 = 1
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_db9954a3fc1f47b0b15bdf220bc09b6b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
        v12 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                v12[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33,v32],v1[v33,v32]),v1[v33,v32],Inf)
            end
        end
        for v34 = 1:v28
            for v35 = 1:v29
                if !isequal(v12[v35,v34],Inf)
                    v0[v35,v34] := v1[v35,v34]
                end
            end
        end
        v13 .= Inf
        for v36 = 1:v28
            for v37 = 1:v29
                if !isequal(v12[v37,v36],Inf)
                    for v38 = 1:v21
                        if !isequal((v12[v37,v36] + v2[v38,v37]),Inf)
                            v13[v38,v36] <<min>>= (v12[v37,v36] + v2[v38,v37])
                        end
                    end
                end
            end
        end
        for v39 = 1:v30
            for v40 = 1:v31
                v3[v40,v39] <<min>>= v13[v40,v39]
            end
        end
        v1 .= Inf
        for v41 = 1:v22
            for v42 = 1:v23
                v1[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v42,v41] >= v4[]),(v3[v42,v41] < v5[])),v3[v42,v41],Inf)
            end
        end
        v14 .= 0
        for v43 = 1:v18
            for v44 = 1:v19
                v14[] += !isequal(v1[v44,v43],v0[v44,v43])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v6,v7,v1,v0,v8,v2,v12,v9,v15,v10,v5,v4,v11,v3
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_nnz#18795 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18765_use_dense#18793 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18765_to_sparse#18794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_alt#18789, ##active#18765_to_sparse#18794, ##active#18765_use_dense#18793, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_f1ec1cfe48944cb4ab9f06f474d69cbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        v12 .= 0
        for v31 = 1:v27
            for v32 = 1:v28
                v12[] += !isequal(v11[v32,v31],Inf)
            end
        end
        v13[] := (v12[] > (0.1 * (finch_size(v11,0) * finch_size(v11,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18793 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18765_alt#18789, ##active#18765_use_dense#18793, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c034f6ff2b3b46df860181798f35f3f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
                end
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 28
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18765_alt#18789, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_550af47d6e604124817e16c13903b7ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 29
# arguments: ##active#18765_stored#18796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18793 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_alt#18789, ##active#18765_use_dense#18793, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_ad3d51e4ebcc4f7d8f42fce42e35fe20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18793 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18765_alt#18789, ##active#18765_use_dense#18793, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_ea5116cf4db247e48c1c5abe4f8662d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: ##active#18765_use_dense#18793 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_alt#18789, ##active#18765_in_dense#18792, ##active#18765_use_dense#18793, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_51aa4fdc32a94923bb36fe1586c9bc9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18765_alt#18789, ##active#18765_in_dense#18792, #D_bucket_prev#18726, #D_reached#18753, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_c12c6d7610bb480299d27a0451026d78(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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

# block kernel 33
# arguments: ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#18765_alt#18789, ##active#18765_in_dense#18792, #D_bucket_prev#18726, #D_reached#18753, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_b5f5ea83f34a4453b23e7475182db192(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_alt#18789, ##active#18765_in_dense#18792, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_26211b316776476bbc68cce3f97c5359(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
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

# block kernel 35
# arguments: ##active#18765_in_dense#18792 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_alt#18797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18765_in_alt#18797, #G_H#18734, #G_L#18731, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
    Finch.@finch_kernel function kernel_f2ed59734f35490892b1d70e3b2c6e2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#18776 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18777 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#18725_prev#18766, #D_bucket#18725, #G_H#18734, #G_L#18731, #bucket#18748, #delta#18723, #init_arg#18776, #init_arg#18777, #start#18724, D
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
    Finch.@finch_kernel function kernel_9a4046404a5f465e813cccb53c635dc5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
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

# block kernel 37
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#18756 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#18749 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18760 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18772 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18773 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#18725_prev#18766, #G_H#18734, #G_L#18731, #active#18767, #bucket#18748, #condition#18760, #delta#18723, #init_arg#18772, #init_arg#18773, #start#18724, D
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
    Finch.@finch_kernel function kernel_c76c35a711b14265a515bd4473806c5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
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

# block kernel 38
# arguments: #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18760 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#18808 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18809 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#18725_prev#18766, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18760, #delta#18723, #init_arg#18808, #init_arg#18809, #start#18724, D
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
    Finch.@finch_kernel function kernel_1b2954013f0c45efb770dad26b672f99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 39
# arguments: ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18760 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18760, #delta#18723, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a07ed7ae7bd7468596b7a5e5691abc2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 40
# arguments: #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_64a4b5c475644eee9cf21ba3e0320969(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v12[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v30,v29] >= v10[]),(v3[v30,v29] < v11[])),v3[v30,v29],Inf)
            end
        end
        v13 .= 0
        for v31 = 1:v27
            for v32 = 1:v28
                v13[] += !isequal(v12[v32,v31],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 41
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18799 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18800 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #init_arg#18799, #init_arg#18800, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_355d4e1db17d45b2b767b66af88fed09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
        v14 .= Inf
        for v37 = 1:v33
            for v38 = 1:v34
                if !isequal(v13[v38,v37],Inf)
                    for v39 = 1:v22
                        if !isequal((v13[v38,v37] + v1[v39,v38]),Inf)
                            v14[v39,v37] <<min>>= (v13[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        for v40 = 1:v35
            for v41 = 1:v36
                v2[v41,v40] <<min>>= v14[v41,v40]
            end
        end
        v0 .= Inf
        for v42 = 1:v23
            for v43 = 1:v24
                v0[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v43,v42] >= v3[]),(v2[v43,v42] < v4[])),v2[v43,v42],Inf)
            end
        end
        v15 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                v15[] += !isequal(v0[v45,v44],v13[v45,v44])
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17[] := finch_size(v5,0)
        v18[] := finch_size(v5,1)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v18,v3,v12,v2
    end
end)

# block kernel 42
# arguments: ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7f70feb5579847aca5609e99d897c8a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_e823bb4661a44c3fbc7cd6d714f44260(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        for v41 = 1:v35
            for v42 = 1:v36
                if !isequal(v15[v42,v41],Inf)
                    v0[v42,v41] := v1[v42,v41]
                end
            end
        end
        v16 .= Inf
        for v43 = 1:v35
            for v44 = 1:v36
                if !isequal(v15[v44,v43],Inf)
                    for v45 = 1:v24
                        if !isequal((v15[v44,v43] + v2[v45,v44]),Inf)
                            v16[v45,v43] <<min>>= (v15[v44,v43] + v2[v45,v44])
                        end
                    end
                end
            end
        end
        for v46 = 1:v37
            for v47 = 1:v38
                v3[v47,v46] <<min>>= v16[v47,v46]
            end
        end
        v1 .= Inf
        for v48 = 1:v25
            for v49 = 1:v26
                v1[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v49,v48] >= v4[]),(v3[v49,v48] < v5[])),v3[v49,v48],Inf)
            end
        end
        v17 .= 0
        for v50 = 1:v21
            for v51 = 1:v22
                v17[] += !isequal(v1[v51,v50],v0[v51,v50])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v15,v12,v18,v13,v5,v4,v14,v3
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_nnz#18804 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18765_to_sparse#18803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_to_sparse#18803, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_d9b276be88ae49628bb35cc83eb60c2b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v14 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                v14[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
            end
        end
        v15 .= 0
        for v38 = 1:v34
            for v39 = 1:v35
                v15[] += !isequal(v14[v39,v38],Inf)
            end
        end
        v16[] := (v15[] > (0.1 * (finch_size(v14,0) * finch_size(v14,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 45
# arguments: #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_728e2e9b10464cf9aa06cd8567a1a2cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_68b9000924b64761bdcaf105d31b511c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(ifelse(!isequal(v0[v34,v33],v1[v34,v33]),v1[v34,v33],Inf),Inf)
                    v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v34,v33],v1[v34,v33]),v1[v34,v33],Inf)
                end
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 47
# arguments: ##active#18765_stored#18805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_18efcb8b081f40f18d08bd8cf053d3ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ab26e87234cc47e6843de3ee7a35439e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 49
# arguments: ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0e7750e482de43c8840da1d31fbdc9f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket_prev#18726, #D_reached#18753, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_5b820e80ecde4f39a2967105562e5665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v2[v38,v37] := v1[v38,v37]
                end
            end
        end
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v24
                        if !isequal((v0[v40,v39] + v3[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v3[v41,v40])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v16,v9,v3,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket_prev#18726, #D_reached#18753, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
    Finch.@finch_kernel function kernel_1dcfdddeabdf40c2bb695c711e7fd72f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v2[v38,v37] := v1[v38,v37]
                end
            end
        end
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v24
                        if !isequal((v0[v40,v39] + v3[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v3[v41,v40])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v16,v8,v3,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_dfd3ce0bbfb44799992ffe23df115c4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
        for v39 = 1:v21
            for v40 = 1:v22
                v0[v40,v39] <<min>>= v1[v40,v39]
            end
        end
        v16 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                v16[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v42,v41] >= v2[]),(v0[v42,v41] < v3[])),v0[v42,v41],Inf)
            end
        end
        v17 .= 0
        for v43 = 1:v37
            for v44 = 1:v38
                v17[] += !isequal(v16[v44,v43],v4[v44,v43])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v9,v16,v4,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 53
# arguments: ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_alt#18806 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_alt#18806, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ccab7f2a74d4481296d18c92d5695bee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_ee9933e66a5445c099f6439387aaf278(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 55
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#18756 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#18749 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18760, #delta#18723, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v22 = 1
        v31 = 1
        v32 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_6fd650ee0b20421baedf3bdca7cf9606(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
        v12 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                v12[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v36,v35] >= v1[]),(v0[v36,v35] < v2[])),v0[v36,v35],Inf)
            end
        end
        v13 .= Inf
        for v37 = 1:v19
            for v38 = 1:v20
                v13[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v38,v37],v12[v38,v37]),v12[v38,v37],Inf)
            end
        end
        for v39 = 1:v31
            for v40 = 1:v32
                if !isequal(v13[v40,v39],Inf)
                    v3[v40,v39] := v12[v40,v39]
                end
            end
        end
        v14 .= Inf
        for v41 = 1:v31
            for v42 = 1:v32
                if !isequal(v13[v42,v41],Inf)
                    for v43 = 1:v22
                        if !isequal((v13[v42,v41] + v4[v43,v42]),Inf)
                            v14[v43,v41] <<min>>= (v13[v42,v41] + v4[v43,v42])
                        end
                    end
                end
            end
        end
        for v44 = 1:v33
            for v45 = 1:v34
                v0[v45,v44] <<min>>= v14[v45,v44]
            end
        end
        v5[] += 1
        v15 .= 0
        for v46 = 1:v17
            for v47 = 1:v18
                v15[] += Finch.and((v0[v47,v46] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v47,v46],Inf))
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v3,v8,v9,v4,v10,v11,v13,v5,v16,v7,v6,v0
    end
end)

# block kernel 56
# arguments: #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_7c5a13296b3e45edb5284ef005cd51f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                v13[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v33,v32] >= v11[]),(v3[v33,v32] < v12[])),v3[v33,v32],Inf)
            end
        end
        v14 .= 0
        for v34 = 1:v30
            for v35 = 1:v31
                v14[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v6,v13,v7,v8,v9,v10,v1,v15,v2,v12,v11,v0,v3
    end
end)

# block kernel 57
# arguments: #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#18799 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18800 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #init_arg#18799, #init_arg#18800, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = 1
        v21 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v36 = 1
        v37 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_4a9346f6e229437f81ca30698336e962(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
        v15 .= Inf
        for v40 = 1:v36
            for v41 = 1:v37
                if !isequal(v14[v41,v40],Inf)
                    for v42 = 1:v23
                        if !isequal((v14[v41,v40] + v1[v42,v41]),Inf)
                            v15[v42,v40] <<min>>= (v14[v41,v40] + v1[v42,v41])
                        end
                    end
                end
            end
        end
        for v43 = 1:v38
            for v44 = 1:v39
                v2[v44,v43] <<min>>= v15[v44,v43]
            end
        end
        v0 .= Inf
        for v45 = 1:v24
            for v46 = 1:v25
                v0[v46,v45] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v46,v45] >= v3[]),(v2[v46,v45] < v4[])),v2[v46,v45],Inf)
            end
        end
        v16 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                v16[] += !isequal(v0[v48,v47],v14[v48,v47])
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v18[] := finch_size(v5,0)
        v19[] := finch_size(v5,1)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v19,v3,v13,v2
    end
end)

# block kernel 58
# arguments: ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c28473d3279b4d50803f11836fa4a534(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_ba44d2e108bf4790852ef49aba80bafc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
        v16 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                v16[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v43,v42],v1[v43,v42]),v1[v43,v42],Inf)
            end
        end
        for v44 = 1:v38
            for v45 = 1:v39
                if !isequal(v16[v45,v44],Inf)
                    v0[v45,v44] := v1[v45,v44]
                end
            end
        end
        v17 .= Inf
        for v46 = 1:v38
            for v47 = 1:v39
                if !isequal(v16[v47,v46],Inf)
                    for v48 = 1:v25
                        if !isequal((v16[v47,v46] + v2[v48,v47]),Inf)
                            v17[v48,v46] <<min>>= (v16[v47,v46] + v2[v48,v47])
                        end
                    end
                end
            end
        end
        for v49 = 1:v40
            for v50 = 1:v41
                v3[v50,v49] <<min>>= v17[v50,v49]
            end
        end
        v1 .= Inf
        for v51 = 1:v26
            for v52 = 1:v27
                v1[v52,v51] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v52,v51] >= v4[]),(v3[v52,v51] < v5[])),v3[v52,v51],Inf)
            end
        end
        v18 .= 0
        for v53 = 1:v22
            for v54 = 1:v23
                v18[] += !isequal(v1[v54,v53],v0[v54,v53])
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v16,v12,v13,v19,v14,v5,v4,v15,v3
    end
end)

# block kernel 60
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_nnz#18804 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18765_to_sparse#18803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_to_sparse#18803, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_1ed30ce521764dd88b19ff6184c154e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        v16 .= 0
        for v41 = 1:v37
            for v42 = 1:v38
                v16[] += !isequal(v15[v42,v41],Inf)
            end
        end
        v17[] := (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 61
# arguments: #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_172ff79a0bd8496dbbcff3511b380018(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
                end
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 62
# arguments: #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_f174ceeac7a342efb03e9ba692aab98a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                if !isequal(ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
                end
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 63
# arguments: ##active#18765_stored#18805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fcea82b4525044e4af05d321160e67f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_17f966c6b6954fa39d508f465c5c6126(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 65
# arguments: ##active#18765_use_dense#18802 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18765_use_dense#18802, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fd4b0ee20d6b454791464baac9592a68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 66
# arguments: #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket_prev#18726, #D_reached#18753, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_dcb04ef495434f37937cbe940a71b70f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                if !isequal(v0[v43,v42],Inf)
                    for v44 = 1:v25
                        if !isequal((v0[v43,v42] + v3[v44,v43]),Inf)
                            v17[v44,v42] <<min>>= (v0[v43,v42] + v3[v44,v43])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 67
# arguments: ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket_prev#18726, #D_reached#18753, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_db9788f8fe45407693566ab95c17485e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                if !isequal(v0[v43,v42],Inf)
                    for v44 = 1:v25
                        if !isequal((v0[v43,v42] + v3[v44,v43]),Inf)
                            v17[v44,v42] <<min>>= (v0[v43,v42] + v3[v44,v43])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 68
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18753 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#18726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#18750 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18759 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_dense#18801, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #D_bucket_prev#18726, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18759, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_9453251e7b4d492a980fea3777621337(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
        for v42 = 1:v22
            for v43 = 1:v23
                v0[v43,v42] <<min>>= v1[v43,v42]
            end
        end
        v17 .= Inf
        for v44 = 1:v20
            for v45 = 1:v21
                v17[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v45,v44] >= v2[]),(v0[v45,v44] < v3[])),v0[v45,v44],Inf)
            end
        end
        v18 .= 0
        for v46 = 1:v40
            for v47 = 1:v41
                v18[] += !isequal(v17[v47,v46],v4[v47,v46])
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v5,v6,v7,v8,v9,v17,v4,v10,v11,v12,v13,v14,v19,v15,v3,v2,v16,v0
    end
end)

# block kernel 69
# arguments: ##active#18765_in_dense#18801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18765_in_alt#18806 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18765_alt#18798, ##active#18765_in_alt#18806, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bed438267485466fbe072d76e381a3ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 70
# arguments: ##active#18765_alt#18798 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #hi#18752, #lo#18751, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_1e2a456567a048f191a922532ffb47a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 71
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_51c4246bee1a4b2a820d15705a99cd6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),v0[v31,v30],Inf)
            end
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 72
# arguments: ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_nnz#18813 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18767_use_dense#18811 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18767_to_sparse#18812 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_to_sparse#18812, ##active#18767_use_dense#18811, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_8d6377423ef740a5990f0aea22359021(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
        v10 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v1[v31,v30]),v1[v31,v30],Inf)
            end
        end
        v11 .= 0
        for v32 = 1:v28
            for v33 = 1:v29
                v11[] += !isequal(v10[v33,v32],Inf)
            end
        end
        v12[] := (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 73
# arguments: #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_use_dense#18811 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_use_dense#18811, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f158decf029f48489dc95d1e107a7e67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
                end
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 74
# arguments: ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_274e35ec381b444da1fba80a304725d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 75
# arguments: ##active#18767_stored#18814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_use_dense#18811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_use_dense#18811, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_fe95fa9176e049f1968b8da1c103ab6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 76
# arguments: ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_use_dense#18811 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_use_dense#18811, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_c89e41fce5ce4dd982f10133e892db81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 77
# arguments: ##active#18767_use_dense#18811 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, ##active#18767_use_dense#18811, #D_bucket#18725, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_93e2465f63ad40cb95a44c9e23eca28a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 78
# arguments: #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#18756 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_reached_heavy#18756, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_1cc21f464575481cb4fb8c2abdac82d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 79
# arguments: ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#18725 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#18756 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #D_reached_heavy#18756, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_5cd17fa9fac04181a2b23c4b94ac5922(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 80
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#18756 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#18748 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18724 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#18725_prev#18766 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_alt#18807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#18734 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18731 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18765 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18767 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#18749 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#18725_prev#18766, ##active#18767_alt#18807, ##active#18767_in_dense#18810, #G_H#18734, #G_L#18731, #active#18765, #active#18767, #bucket#18748, #condition#18760, #delta#18723, #start#18724, D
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
    Finch.@finch_kernel function kernel_8afbe850e7284da49d543130a0e2c525(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 81
# arguments: ##active#18767_in_dense#18810 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18767_in_alt#18815 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18767_in_alt#18815, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c00c68f1f2bc4e849d406849151e43fc(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 82
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18843, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9e7e1ad51ffb45b5affe0f7db2f0326e(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#18778 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18779 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#18768, #init_arg#18778, #init_arg#18779, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_b0423a348841454b8a0c6160b834ff89(v0,v1,v2,v3,v4,v5,v6)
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

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#18817 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#18818 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#18768, #init_arg#18817, #init_arg#18818, D, G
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
    Finch.@finch_kernel function kernel_3a5f2647146f4db9a08e32993906e8ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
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
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 85
# arguments: ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#18834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18769_alt#18816, ##active#18769_in_dense#18819, #D_prev#18768, #changed#18834, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6137333dae37405bb67a6f7d957a0729(v0,v1,v2,v3,v4,v5)
        v4[] := true
        v5[] := true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 86
# arguments: #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18769_alt#18816, ##active#18769_in_dense#18819, #D_prev#18768, #active#18769, #changed#18825, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v13 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_c73812899d4a4db596cea110399d582f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v16,v17,v18,v19)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21,v20],v1[v21,v20]),v1[v21,v20],Inf)
            end
        end
        for v22 = 1:v16
            for v23 = 1:v17
                if !isequal(v5[v23,v22],Inf)
                    v0[v23,v22] := v1[v23,v22]
                end
            end
        end
        v6 .= Inf
        for v24 = 1:v16
            for v25 = 1:v17
                if !isequal(v5[v25,v24],Inf)
                    for v26 = 1:v13
                        v6[v26,v24] <<min>>= (v5[v25,v24] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v18
            for v28 = 1:v19
                v1[v28,v27] <<min>>= v6[v28,v27]
            end
        end
        v7[] := true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 87
# arguments: #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_in_dense#18819, #D_prev#18768, #active#18769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f823de4b823f4a6b9cabb1e1ff48071a(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 88
# arguments: #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_nnz#18822 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18769_use_dense#18820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18769_to_sparse#18821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_to_sparse#18821, ##active#18769_use_dense#18820, #D_prev#18768, #active#18769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_bf14bbd551ef410d9b9a749e6256ceea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
        v5 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22,v21],v1[v22,v21]),v1[v22,v21],Inf)
            end
        end
        v6 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v6[] += !isequal(v5[v24,v23],Inf)
            end
        end
        v7[] := (v6[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 89
# arguments: #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_use_dense#18820 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_use_dense#18820, #D_prev#18768, #active#18769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_501527f505014da6825e0f785cb27c85(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                if !isequal(v0[v20,v19],Inf)
                    v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
                end
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 90
# arguments: #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, #D_prev#18768, #active#18769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_092b9d6f3455441d8ef991a291ba29cd(v0,v1,v2,v3,v4,v5,v6,v7)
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

# block kernel 91
# arguments: ##active#18769_stored#18823 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_use_dense#18820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_use_dense#18820, #D_prev#18768, #active#18769, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_125d622ae2e646f097ad3ba4208b4171(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 92
# arguments: ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_use_dense#18820 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_use_dense#18820, #D_prev#18768, #active#18769, D, G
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
    Finch.@finch_kernel function kernel_937c342384e24e1e8c93a9832447dec7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 93
# arguments: ##active#18769_use_dense#18820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_in_dense#18819, ##active#18769_use_dense#18820, #D_prev#18768, #active#18769, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_418c994e983649f9848e2a6e47a0756b(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 94
# arguments: #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_in_dense#18819, #D_prev#18768, #active#18769, D, D_new, G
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
    Finch.@finch_kernel function kernel_3ae7049e47c24f788bd38fa5b63ce2df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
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

# block kernel 95
# arguments: ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#18768_prev#18826, ##active#18769_alt#18816, ##active#18769_in_dense#18819, #D_prev#18768, #active#18769, D, D_new, G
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
    Finch.@finch_kernel function kernel_7f49062a3d5e4b1dbdaead5076795b39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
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

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18768 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_prev#18826 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_alt#18816 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#18769 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18768_changed#18829 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#18833 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#18825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18769_alt#18816, ##active#18769_in_dense#18819, #D_prev#18768, #active#18769, #changed#18825, D, G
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
    Finch.@finch_kernel function kernel_373720cf6e384a008c1360489275db97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 97
# arguments: ##active#18769_in_dense#18819 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18769_in_alt#18824 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18769_in_alt#18824, D
# reuses kernel_c00c68f1f2bc4e849d406849151e43fc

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
    local D, _ok_18762, _condition_18763, _delta_18723, _start_18724, _init_arg_18727, _init_arg_18728, _D_bucket_18725, _ok_18737, _condition_18761, _bucket_18738, _remaining_18739, _condition_18747, _init_arg_18770, _init_arg_18771, _active_18764, _lo_18741, _hi_18742, _count_18740, _condition_18746, _D_bucket_prev_18726, _D_reached_18743, _init_arg_18781, _init_arg_18782, __active_18764_alt_18780, __active_18764_in_dense_18783, __active_18764_nnz_18786, __active_18764_use_dense_18784, __active_18764_to_sparse_18785, __active_18764_stored_18787, __active_18764_in_alt_18788, _G_L_18731, _G_H_18734, _bucket_18748, _remaining_18749, _condition_18760, _lo_18751, _hi_18752, _count_18750, _condition_18759, _init_arg_18774, _init_arg_18775, _active_18765, _D_reached_18753, _init_arg_18790, _init_arg_18791, __active_18765_alt_18789, __active_18765_in_dense_18792, __active_18765_nnz_18795, __active_18765_use_dense_18793, __active_18765_to_sparse_18794, __active_18765_stored_18796, __active_18765_in_alt_18797, __D_bucket_18725_prev_18766, _init_arg_18776, _init_arg_18777, _active_18767, _D_reached_heavy_18756, _init_arg_18772, _init_arg_18773, _init_arg_18808, _init_arg_18809, __active_18767_alt_18807, __active_18767_in_dense_18810, _init_arg_18799, _init_arg_18800, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18765_nnz_18804, __active_18765_use_dense_18802, __active_18765_to_sparse_18803, __active_18765_stored_18805, __active_18765_in_alt_18806, __active_18767_nnz_18813, __active_18767_use_dense_18811, __active_18767_to_sparse_18812, __active_18767_stored_18814, __active_18767_in_alt_18815, _changed_18843, _D_prev_18768, _init_arg_18778, _init_arg_18779, _active_18769, D_new, _init_arg_18817, _init_arg_18818, __active_18769_alt_18816, __active_18769_in_dense_18819, _changed_18834, _changed_18825, __D_prev_18768_prev_18826, __active_18769_nnz_18822, __active_18769_use_dense_18820, __active_18769_to_sparse_18821, __active_18769_stored_18823, __D_prev_18768_changed_18829, _D_changed_18833, __active_18769_in_alt_18824
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_18762 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_18763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_18763, D, G, ) = kernel_ffee4736111f4859b29f664843a114cd(S, G, D, _ok_18762, _condition_18763, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_18762 = glam_release!(_ok_18762, glam_args)
    if _condition_18763[]
        _condition_18763 = glam_release!(_condition_18763, glam_args)
        _delta_18723 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_18724 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_18727 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_18728 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_18723, _init_arg_18727, _init_arg_18728, _start_18724, D, G, ) = kernel_6a9a45dda13646f3955692b570ff0ec0(D, G, _delta_18723, _start_18724, _init_arg_18727, _init_arg_18728, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_18725 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18727[]) * Int(_init_arg_18728[]))), Int(_init_arg_18728[])), Int(_init_arg_18727[])))
        _init_arg_18727 = glam_release!(_init_arg_18727, glam_args)
        _init_arg_18728 = glam_release!(_init_arg_18728, glam_args)
        _ok_18737 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_18761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_18725, _condition_18761, _delta_18723, _start_18724, D, G, ) = kernel_471f1fd27b754495ba54904bf7d8d9ad(G, _delta_18723, _D_bucket_18725, _start_18724, D, _ok_18737, _condition_18761, finch_size(G, 0), finch_size(G, 1))
        _ok_18737 = glam_release!(_ok_18737, glam_args)
        if _condition_18761[]
            _condition_18761 = glam_release!(_condition_18761, glam_args)
            _bucket_18738 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18739 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18747 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_18770 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_18771 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_18738, _condition_18747, _delta_18723, _init_arg_18770, _init_arg_18771, _start_18724, D, G, ) = kernel_3061b6ac69f54a2d879ed52295f2a0b1(_D_bucket_18725, _delta_18723, _start_18724, D, G, _bucket_18738, _remaining_18739, _condition_18747, _init_arg_18770, _init_arg_18771)
            _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
            _remaining_18739 = glam_release!(_remaining_18739, glam_args)
            _active_18764 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18770[]) * Int(_init_arg_18771[]))), Int(_init_arg_18771[])), Int(_init_arg_18770[])))
            _init_arg_18770 = glam_release!(_init_arg_18770, glam_args)
            _init_arg_18771 = glam_release!(_init_arg_18771, glam_args)
            while _condition_18747[]
                _condition_18747 = glam_release!(_condition_18747, glam_args)
                _lo_18741 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18742 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18740 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18746 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_18725, _active_18764, _bucket_18738, _condition_18746, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_dce5bc751187463ea15a49ece091d43d(_start_18724, _bucket_18738, _delta_18723, D, _active_18764, G, _lo_18741, _hi_18742, _D_bucket_18725, _count_18740, _condition_18746, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                _count_18740 = glam_release!(_count_18740, glam_args)
                while _condition_18746[]
                    _condition_18746 = glam_release!(_condition_18746, glam_args)
                    _D_bucket_prev_18726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                    _D_reached_18743 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                    _count_18740 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18746 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_18781 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_18782 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_bucket_prev_18726, _D_bucket_18725 = _D_bucket_18725, _D_bucket_prev_18726
                    (_D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _condition_18746, _delta_18723, _hi_18742, _init_arg_18781, _init_arg_18782, _lo_18741, _start_18724, D, G, ) = kernel_4145267fae444d8285c666649783dfe0(_D_bucket_18725, G, D, _lo_18741, _hi_18742, _active_18764, _bucket_18738, _delta_18723, _start_18724, _D_bucket_prev_18726, _D_reached_18743, _count_18740, _condition_18746, _init_arg_18781, _init_arg_18782, finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_reached_18743, 0), finch_size(_D_reached_18743, 1))
                    _D_reached_18743 = glam_release!(_D_reached_18743, glam_args)
                    _count_18740 = glam_release!(_count_18740, glam_args)
                    __active_18764_alt_18780 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18781[]) * Int(_init_arg_18782[]))), Int(_init_arg_18782[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18781[]) + 1)), zeros(Bool, Int(_init_arg_18781[]) * Int(_init_arg_18782[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18781[])))
                    _init_arg_18781 = glam_release!(_init_arg_18781, glam_args)
                    _init_arg_18782 = glam_release!(_init_arg_18782, glam_args)
                    __active_18764_in_dense_18783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_18764_alt_18780, __active_18764_in_dense_18783, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _condition_18746, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_858d47c180ee44d98c7cf79429d632e5(__active_18764_alt_18780, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _condition_18746, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, __active_18764_in_dense_18783)
                    while _condition_18746[]
                        _condition_18746 = glam_release!(_condition_18746, glam_args)
                        _active_18764 = glam_release!(_active_18764, glam_args)
                        _active_18764 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                        _D_reached_18743 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                        _count_18740 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18746 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_18764_alt_18780, __active_18764_in_dense_18783, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _condition_18746, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_1342057e1a0b4212a19f1e331e9d0e9c(_D_bucket_prev_18726, _D_bucket_18725, G, D, _lo_18741, _hi_18742, __active_18764_alt_18780, __active_18764_in_dense_18783, _bucket_18738, _delta_18723, _start_18724, _active_18764, _D_reached_18743, _count_18740, _condition_18746, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_18764, 0), finch_size(_active_18764, 1), finch_size(_D_reached_18743, 0), finch_size(_D_reached_18743, 1))
                        _D_reached_18743 = glam_release!(_D_reached_18743, glam_args)
                        _count_18740 = glam_release!(_count_18740, glam_args)
                        while _condition_18746[]
                            _condition_18746 = glam_release!(_condition_18746, glam_args)
                            if __active_18764_in_dense_18783[]
                                __active_18764_in_dense_18783 = glam_release!(__active_18764_in_dense_18783, glam_args)
                                _active_18764 = glam_release!(_active_18764, glam_args)
                                _active_18764 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                __active_18764_nnz_18786 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_18764_use_dense_18784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_18764_to_sparse_18785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_18764_alt_18780, __active_18764_to_sparse_18785, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_ed5321909da144da92c1b849d9f7cb7e(_D_bucket_prev_18726, _D_bucket_18725, __active_18764_alt_18780, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, _active_18764, __active_18764_nnz_18786, __active_18764_use_dense_18784, __active_18764_to_sparse_18785, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_active_18764, 0), finch_size(_active_18764, 1))
                                __active_18764_nnz_18786 = glam_release!(__active_18764_nnz_18786, glam_args)
                                if __active_18764_to_sparse_18785[]
                                    __active_18764_to_sparse_18785 = glam_release!(__active_18764_to_sparse_18785, glam_args)
                                    __active_18764_alt_18780 = glam_release!(__active_18764_alt_18780, glam_args)
                                    __active_18764_alt_18780 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18764, 0), finch_size(_active_18764, 1), ))
                                    (__active_18764_alt_18780, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_863f5daa72d04d7cb0942f18cc5c43ff(_active_18764, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, __active_18764_alt_18780, finch_size(_active_18764, 0), finch_size(_active_18764, 1))
                                else
                                    __active_18764_to_sparse_18785 = glam_release!(__active_18764_to_sparse_18785, glam_args)
                                end
                            else
                                __active_18764_in_dense_18783 = glam_release!(__active_18764_in_dense_18783, glam_args)
                                __active_18764_alt_18780 = glam_release!(__active_18764_alt_18780, glam_args)
                                __active_18764_alt_18780 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                (__active_18764_alt_18780, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_8c52452963704b7b8d5ca23ee086631a(_D_bucket_prev_18726, _D_bucket_18725, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, __active_18764_alt_18780, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1))
                                __active_18764_stored_18787 = glam_dimension_size(__active_18764_alt_18780, 1)
                                __active_18764_use_dense_18784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_18764_alt_18780, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_c204c9ab66fc4cd89c7089878dbc4ba6(__active_18764_stored_18787, __active_18764_alt_18780, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, __active_18764_use_dense_18784)
                                __active_18764_stored_18787 = glam_release!(__active_18764_stored_18787, glam_args)
                                if __active_18764_use_dense_18784[]
                                    _active_18764 = glam_release!(_active_18764, glam_args)
                                    _active_18764 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18764_alt_18780, 0), finch_size(__active_18764_alt_18780, 1), ))
                                    (__active_18764_alt_18780, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_d78fb3101862464e9fa97c652d2096f6(__active_18764_alt_18780, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, _active_18764, finch_size(__active_18764_alt_18780, 0), finch_size(__active_18764_alt_18780, 1))
                                end
                            end
                            __active_18764_in_dense_18783 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_18764_alt_18780, __active_18764_in_dense_18783, __active_18764_use_dense_18784, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_248ff33386d6431591d9fb221358b765(__active_18764_use_dense_18784, __active_18764_alt_18780, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, __active_18764_in_dense_18783)
                            if __active_18764_use_dense_18784[]
                                __active_18764_use_dense_18784 = glam_release!(__active_18764_use_dense_18784, glam_args)
                                _D_reached_18743 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18764, 0), finch_size(G, 1), ))
                                (__active_18764_alt_18780, __active_18764_in_dense_18783, _D_bucket_prev_18726, _D_reached_18743, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_51eeb4de22b043b1bb0c39597bd09b40(_active_18764, _D_bucket_18725, _D_bucket_prev_18726, G, __active_18764_alt_18780, __active_18764_in_dense_18783, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, _D_reached_18743, finch_size(_active_18764, 0), finch_size(_active_18764, 1), finch_size(G, 1))
                                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                            else
                                __active_18764_use_dense_18784 = glam_release!(__active_18764_use_dense_18784, glam_args)
                                _D_reached_18743 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_18764_alt_18780, 0), finch_size(G, 1), ))
                                (__active_18764_alt_18780, __active_18764_in_dense_18783, _D_bucket_prev_18726, _D_reached_18743, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_4744097eba0b497bbdeff586b870dbed(__active_18764_alt_18780, _D_bucket_18725, _D_bucket_prev_18726, G, __active_18764_in_dense_18783, _active_18764, _bucket_18738, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, _D_reached_18743, finch_size(__active_18764_alt_18780, 0), finch_size(__active_18764_alt_18780, 1), finch_size(G, 1))
                                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                            end
                            _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_18740 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_18746 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_18764_alt_18780, __active_18764_in_dense_18783, _D_bucket_18725, _D_bucket_prev_18726, _active_18764, _bucket_18738, _condition_18746, _delta_18723, _hi_18742, _lo_18741, _start_18724, D, G, ) = kernel_23faf92becf04629b7b37b328d82f5b5(D, _D_reached_18743, _lo_18741, _hi_18742, _D_bucket_prev_18726, __active_18764_alt_18780, __active_18764_in_dense_18783, _active_18764, _bucket_18738, _delta_18723, _start_18724, G, _D_bucket_18725, _count_18740, _condition_18746, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_18743, 0), finch_size(_D_reached_18743, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                            _D_reached_18743 = glam_release!(_D_reached_18743, glam_args)
                            _count_18740 = glam_release!(_count_18740, glam_args)
                        end
                        _condition_18746 = glam_release!(_condition_18746, glam_args)
                        break
                    end
                    _condition_18746 = glam_release!(_condition_18746, glam_args)
                    __active_18764_in_alt_18788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_18764_alt_18780, __active_18764_in_alt_18788, _active_18764, _bucket_18738, _delta_18723, _start_18724, D, G, ) = kernel_5486954d40aa4c61be2b2b6bf72cfa61(__active_18764_in_dense_18783, __active_18764_alt_18780, _active_18764, _bucket_18738, _delta_18723, _start_18724, D, G, __active_18764_in_alt_18788)
                    __active_18764_in_dense_18783 = glam_release!(__active_18764_in_dense_18783, glam_args)
                    _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                    _D_bucket_prev_18726 = glam_release!(_D_bucket_prev_18726, glam_args)
                    _hi_18742 = glam_release!(_hi_18742, glam_args)
                    _lo_18741 = glam_release!(_lo_18741, glam_args)
                    if __active_18764_in_alt_18788[]
                        __active_18764_in_alt_18788 = glam_release!(__active_18764_in_alt_18788, glam_args)
                        _active_18764 = glam_release!(_active_18764, glam_args)
                        _active_18764 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18764_alt_18780, 0), finch_size(__active_18764_alt_18780, 1), ))
                        (_active_18764, _bucket_18738, _delta_18723, _start_18724, D, G, ) = kernel_21a374ee008b44e2b435af48e8c0a3c2(__active_18764_alt_18780, _bucket_18738, _delta_18723, _start_18724, D, G, _active_18764, finch_size(__active_18764_alt_18780, 0), finch_size(__active_18764_alt_18780, 1))
                        __active_18764_alt_18780 = glam_release!(__active_18764_alt_18780, glam_args)
                    else
                        __active_18764_in_alt_18788 = glam_release!(__active_18764_in_alt_18788, glam_args)
                        __active_18764_alt_18780 = glam_release!(__active_18764_alt_18780, glam_args)
                    end
                    break
                end
                _condition_18746 = glam_release!(_condition_18746, glam_args)
                _remaining_18739 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18747 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_18764, _bucket_18738, _condition_18747, _delta_18723, _start_18724, D, G, ) = kernel_cbd147ce895f4a6aa6dd8dde135ae196(_bucket_18738, D, _start_18724, _delta_18723, _active_18764, G, _remaining_18739, _condition_18747, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                _hi_18742 = glam_release!(_hi_18742, glam_args)
                _lo_18741 = glam_release!(_lo_18741, glam_args)
                _remaining_18739 = glam_release!(_remaining_18739, glam_args)
            end
            _condition_18747 = glam_release!(_condition_18747, glam_args)
            _active_18764 = glam_release!(_active_18764, glam_args)
            _bucket_18738 = glam_release!(_bucket_18738, glam_args)
            _delta_18723 = glam_release!(_delta_18723, glam_args)
            _start_18724 = glam_release!(_start_18724, glam_args)
        else
            _condition_18761 = glam_release!(_condition_18761, glam_args)
            _G_L_18731 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_18734 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_18748 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_18734, _G_L_18731, _bucket_18748, _condition_18760, _delta_18723, _start_18724, D, ) = kernel_a37174cca1e843959c6a75fd73857707(_delta_18723, G, _start_18724, D, _G_L_18731, _G_H_18734, _bucket_18748, _remaining_18749, _condition_18760, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
            _remaining_18749 = glam_release!(_remaining_18749, glam_args)
            while _condition_18760[]
                _condition_18760 = glam_release!(_condition_18760, glam_args)
                _lo_18751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_18725, _G_H_18734, _G_L_18731, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_924e62e3687b45328be67b723855beb3(_start_18724, _bucket_18748, _delta_18723, D, _G_H_18734, _G_L_18731, _lo_18751, _hi_18752, _D_bucket_18725, _count_18750, _condition_18759, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                _count_18750 = glam_release!(_count_18750, glam_args)
                while _condition_18759[]
                    _condition_18759 = glam_release!(_condition_18759, glam_args)
                    _D_bucket_prev_18726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                    _init_arg_18774 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_18775 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _init_arg_18774, _init_arg_18775, _lo_18751, _start_18724, D, ) = kernel_9024fe8cf4b34523b084b613e5fe6702(_D_bucket_18725, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_bucket_prev_18726, _init_arg_18774, _init_arg_18775, finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                    _active_18765 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18774[]) * Int(_init_arg_18775[]))), Int(_init_arg_18775[])), Int(_init_arg_18774[])))
                    _init_arg_18774 = glam_release!(_init_arg_18774, glam_args)
                    _init_arg_18775 = glam_release!(_init_arg_18775, glam_args)
                    _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                    _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_18790 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_18791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _init_arg_18790, _init_arg_18791, _lo_18751, _start_18724, D, ) = kernel_8a68d30f39b5455f8932eff3eddcc2ec(_D_bucket_18725, _G_L_18731, D, _lo_18751, _hi_18752, _D_bucket_prev_18726, _active_18765, _G_H_18734, _bucket_18748, _delta_18723, _start_18724, _D_reached_18753, _count_18750, _condition_18759, _init_arg_18790, _init_arg_18791, finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_L_18731, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1))
                    _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                    _active_18765 = glam_release!(_active_18765, glam_args)
                    _count_18750 = glam_release!(_count_18750, glam_args)
                    __active_18765_alt_18789 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18790[]) * Int(_init_arg_18791[]))), Int(_init_arg_18791[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18790[]) + 1)), zeros(Bool, Int(_init_arg_18790[]) * Int(_init_arg_18791[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18790[])))
                    _init_arg_18790 = glam_release!(_init_arg_18790, glam_args)
                    _init_arg_18791 = glam_release!(_init_arg_18791, glam_args)
                    __active_18765_in_dense_18792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_18765_alt_18789, __active_18765_in_dense_18792, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_53d9da5dec1744b29bec95212e4fd0c7(__active_18765_alt_18789, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_dense_18792)
                    while _condition_18759[]
                        _condition_18759 = glam_release!(_condition_18759, glam_args)
                        _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                        _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                        _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_18765_alt_18789, __active_18765_in_dense_18792, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_db9954a3fc1f47b0b15bdf220bc09b6b(_D_bucket_prev_18726, _D_bucket_18725, _G_L_18731, D, _lo_18751, _hi_18752, __active_18765_alt_18789, __active_18765_in_dense_18792, _G_H_18734, _bucket_18748, _delta_18723, _start_18724, _active_18765, _D_reached_18753, _count_18750, _condition_18759, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_L_18731, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_18765, 0), finch_size(_active_18765, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1))
                        _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                        _count_18750 = glam_release!(_count_18750, glam_args)
                        while _condition_18759[]
                            _condition_18759 = glam_release!(_condition_18759, glam_args)
                            if __active_18765_in_dense_18792[]
                                __active_18765_in_dense_18792 = glam_release!(__active_18765_in_dense_18792, glam_args)
                                _active_18765 = glam_release!(_active_18765, glam_args)
                                _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                __active_18765_nnz_18795 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_18765_use_dense_18793 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_18765_to_sparse_18794 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_18765_alt_18789, __active_18765_to_sparse_18794, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_f1ec1cfe48944cb4ab9f06f474d69cbe(_D_bucket_prev_18726, _D_bucket_18725, __active_18765_alt_18789, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, __active_18765_nnz_18795, __active_18765_use_dense_18793, __active_18765_to_sparse_18794, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_active_18765, 0), finch_size(_active_18765, 1))
                                __active_18765_nnz_18795 = glam_release!(__active_18765_nnz_18795, glam_args)
                                if __active_18765_to_sparse_18794[]
                                    __active_18765_to_sparse_18794 = glam_release!(__active_18765_to_sparse_18794, glam_args)
                                    __active_18765_alt_18789 = glam_release!(__active_18765_alt_18789, glam_args)
                                    __active_18765_alt_18789 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18765, 0), finch_size(_active_18765, 1), ))
                                    (__active_18765_alt_18789, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_c034f6ff2b3b46df860181798f35f3f6(_active_18765, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_alt_18789, finch_size(_active_18765, 0), finch_size(_active_18765, 1))
                                else
                                    __active_18765_to_sparse_18794 = glam_release!(__active_18765_to_sparse_18794, glam_args)
                                end
                            else
                                __active_18765_in_dense_18792 = glam_release!(__active_18765_in_dense_18792, glam_args)
                                __active_18765_alt_18789 = glam_release!(__active_18765_alt_18789, glam_args)
                                __active_18765_alt_18789 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                (__active_18765_alt_18789, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_550af47d6e604124817e16c13903b7ad(_D_bucket_prev_18726, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_alt_18789, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1))
                                __active_18765_stored_18796 = glam_dimension_size(__active_18765_alt_18789, 1)
                                __active_18765_use_dense_18793 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_18765_alt_18789, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_ad3d51e4ebcc4f7d8f42fce42e35fe20(__active_18765_stored_18796, __active_18765_alt_18789, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_use_dense_18793)
                                __active_18765_stored_18796 = glam_release!(__active_18765_stored_18796, glam_args)
                                if __active_18765_use_dense_18793[]
                                    _active_18765 = glam_release!(_active_18765, glam_args)
                                    _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18765_alt_18789, 0), finch_size(__active_18765_alt_18789, 1), ))
                                    (__active_18765_alt_18789, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_ea5116cf4db247e48c1c5abe4f8662d4(__active_18765_alt_18789, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, finch_size(__active_18765_alt_18789, 0), finch_size(__active_18765_alt_18789, 1))
                                end
                            end
                            __active_18765_in_dense_18792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_18765_alt_18789, __active_18765_in_dense_18792, __active_18765_use_dense_18793, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_51aa4fdc32a94923bb36fe1586c9bc9a(__active_18765_use_dense_18793, __active_18765_alt_18789, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_dense_18792)
                            if __active_18765_use_dense_18793[]
                                __active_18765_use_dense_18793 = glam_release!(__active_18765_use_dense_18793, glam_args)
                                _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18765, 0), finch_size(_G_L_18731, 1), ))
                                (__active_18765_alt_18789, __active_18765_in_dense_18792, _D_bucket_prev_18726, _D_reached_18753, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_c12c6d7610bb480299d27a0451026d78(_active_18765, _D_bucket_18725, _D_bucket_prev_18726, _G_L_18731, __active_18765_alt_18789, __active_18765_in_dense_18792, _G_H_18734, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_reached_18753, finch_size(_active_18765, 0), finch_size(_active_18765, 1), finch_size(_G_L_18731, 1))
                                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                            else
                                __active_18765_use_dense_18793 = glam_release!(__active_18765_use_dense_18793, glam_args)
                                _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_18765_alt_18789, 0), finch_size(_G_L_18731, 1), ))
                                (__active_18765_alt_18789, __active_18765_in_dense_18792, _D_bucket_prev_18726, _D_reached_18753, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_b5f5ea83f34a4453b23e7475182db192(__active_18765_alt_18789, _D_bucket_18725, _D_bucket_prev_18726, _G_L_18731, __active_18765_in_dense_18792, _G_H_18734, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_reached_18753, finch_size(__active_18765_alt_18789, 0), finch_size(__active_18765_alt_18789, 1), finch_size(_G_L_18731, 1))
                                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                            end
                            _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_18765_alt_18789, __active_18765_in_dense_18792, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_26211b316776476bbc68cce3f97c5359(D, _D_reached_18753, _lo_18751, _hi_18752, _D_bucket_prev_18726, __active_18765_alt_18789, __active_18765_in_dense_18792, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _start_18724, _D_bucket_18725, _count_18750, _condition_18759, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                            _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                            _count_18750 = glam_release!(_count_18750, glam_args)
                        end
                        _condition_18759 = glam_release!(_condition_18759, glam_args)
                        break
                    end
                    _condition_18759 = glam_release!(_condition_18759, glam_args)
                    __active_18765_in_alt_18797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_18765_in_alt_18797, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_f2ed59734f35490892b1d70e3b2c6e2c(__active_18765_in_dense_18792, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_alt_18797)
                    __active_18765_alt_18789 = glam_release!(__active_18765_alt_18789, glam_args)
                    __active_18765_in_dense_18792 = glam_release!(__active_18765_in_dense_18792, glam_args)
                    _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                    _D_bucket_prev_18726 = glam_release!(_D_bucket_prev_18726, glam_args)
                    _active_18765 = glam_release!(_active_18765, glam_args)
                    if __active_18765_in_alt_18797[]
                        __active_18765_in_alt_18797 = glam_release!(__active_18765_in_alt_18797, glam_args)
                    else
                        __active_18765_in_alt_18797 = glam_release!(__active_18765_in_alt_18797, glam_args)
                    end
                    break
                end
                _condition_18759 = glam_release!(_condition_18759, glam_args)
                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_18725_prev_18766 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_18776 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_18777 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_18725_prev_18766, _D_bucket_18725, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _init_arg_18776, _init_arg_18777, _start_18724, D, ) = kernel_9a4046404a5f465e813cccb53c635dc5(D, _lo_18751, _hi_18752, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _start_18724, _D_bucket_18725, __D_bucket_18725_prev_18766, _init_arg_18776, _init_arg_18777, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                _hi_18752 = glam_release!(_hi_18752, glam_args)
                _lo_18751 = glam_release!(_lo_18751, glam_args)
                _active_18767 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18776[]) * Int(_init_arg_18777[]))), Int(_init_arg_18777[])), Int(_init_arg_18776[])))
                _init_arg_18776 = glam_release!(_init_arg_18776, glam_args)
                _init_arg_18777 = glam_release!(_init_arg_18777, glam_args)
                _D_reached_heavy_18756 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18725, 0), finch_size(_G_H_18734, 1), ))
                _remaining_18749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_18772 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_18773 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_18725_prev_18766, _G_H_18734, _G_L_18731, _active_18767, _bucket_18748, _condition_18760, _delta_18723, _init_arg_18772, _init_arg_18773, _start_18724, D, ) = kernel_c76c35a711b14265a515bd4473806c5e(_D_bucket_18725, _G_H_18734, D, _bucket_18748, _start_18724, _delta_18723, __D_bucket_18725_prev_18766, _G_L_18731, _active_18767, _D_reached_heavy_18756, _remaining_18749, _condition_18760, _init_arg_18772, _init_arg_18773, finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_H_18734, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_18756, 0), finch_size(_D_reached_heavy_18756, 1))
                _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                _D_reached_heavy_18756 = glam_release!(_D_reached_heavy_18756, glam_args)
                _remaining_18749 = glam_release!(_remaining_18749, glam_args)
                _active_18765 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18772[]) * Int(_init_arg_18773[]))), Int(_init_arg_18773[])), Int(_init_arg_18772[])))
                _init_arg_18772 = glam_release!(_init_arg_18772, glam_args)
                _init_arg_18773 = glam_release!(_init_arg_18773, glam_args)
                _init_arg_18808 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_18809 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_18725_prev_18766, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18760, _delta_18723, _init_arg_18808, _init_arg_18809, _start_18724, D, ) = kernel_1b2954013f0c45efb770dad26b672f99(_active_18767, __D_bucket_18725_prev_18766, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18760, _delta_18723, _start_18724, D, _init_arg_18808, _init_arg_18809)
                _active_18767 = glam_release!(_active_18767, glam_args)
                __active_18767_alt_18807 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18808[]) * Int(_init_arg_18809[]))), Int(_init_arg_18809[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18808[]) + 1)), zeros(Bool, Int(_init_arg_18808[]) * Int(_init_arg_18809[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18808[])))
                _init_arg_18808 = glam_release!(_init_arg_18808, glam_args)
                _init_arg_18809 = glam_release!(_init_arg_18809, glam_args)
                __active_18767_in_dense_18810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18760, _delta_18723, _start_18724, D, ) = kernel_a07ed7ae7bd7468596b7a5e5691abc2c(__D_bucket_18725_prev_18766, __active_18767_alt_18807, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18760, _delta_18723, _start_18724, D, __active_18767_in_dense_18810)
                while _condition_18760[]
                    _condition_18760 = glam_release!(_condition_18760, glam_args)
                    _lo_18751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_18752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_64a4b5c475644eee9cf21ba3e0320969(_start_18724, _bucket_18748, _delta_18723, D, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _lo_18751, _hi_18752, _D_bucket_18725, _count_18750, _condition_18759, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                    _count_18750 = glam_release!(_count_18750, glam_args)
                    while _condition_18759[]
                        _condition_18759 = glam_release!(_condition_18759, glam_args)
                        _D_bucket_prev_18726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                        _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                        _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_18799 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_18800 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_18726, _D_bucket_18725 = _D_bucket_18725, _D_bucket_prev_18726
                        (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _init_arg_18799, _init_arg_18800, _lo_18751, _start_18724, D, ) = kernel_355d4e1db17d45b2b767b66af88fed09(_D_bucket_18725, _G_L_18731, D, _lo_18751, _hi_18752, _active_18765, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _bucket_18748, _delta_18723, _start_18724, _D_bucket_prev_18726, _D_reached_18753, _count_18750, _condition_18759, _init_arg_18799, _init_arg_18800, finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_L_18731, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1))
                        _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                        _count_18750 = glam_release!(_count_18750, glam_args)
                        __active_18765_alt_18798 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18799[]) * Int(_init_arg_18800[]))), Int(_init_arg_18800[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18799[]) + 1)), zeros(Bool, Int(_init_arg_18799[]) * Int(_init_arg_18800[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18799[])))
                        _init_arg_18799 = glam_release!(_init_arg_18799, glam_args)
                        _init_arg_18800 = glam_release!(_init_arg_18800, glam_args)
                        __active_18765_in_dense_18801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_7f70feb5579847aca5609e99d897c8a1(__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_dense_18801)
                        while _condition_18759[]
                            _condition_18759 = glam_release!(_condition_18759, glam_args)
                            _active_18765 = glam_release!(_active_18765, glam_args)
                            _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                            _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                            _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_e823bb4661a44c3fbc7cd6d714f44260(_D_bucket_prev_18726, _D_bucket_18725, _G_L_18731, D, _lo_18751, _hi_18752, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _bucket_18748, _delta_18723, _start_18724, _active_18765, _D_reached_18753, _count_18750, _condition_18759, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_L_18731, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_18765, 0), finch_size(_active_18765, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1))
                            _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                            _count_18750 = glam_release!(_count_18750, glam_args)
                            while _condition_18759[]
                                _condition_18759 = glam_release!(_condition_18759, glam_args)
                                if __active_18765_in_dense_18801[]
                                    __active_18765_in_dense_18801 = glam_release!(__active_18765_in_dense_18801, glam_args)
                                    _active_18765 = glam_release!(_active_18765, glam_args)
                                    _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                    __active_18765_nnz_18804 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_18765_use_dense_18802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_18765_to_sparse_18803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_to_sparse_18803, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_d9b276be88ae49628bb35cc83eb60c2b(_D_bucket_prev_18726, _D_bucket_18725, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, __active_18765_nnz_18804, __active_18765_use_dense_18802, __active_18765_to_sparse_18803, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_active_18765, 0), finch_size(_active_18765, 1))
                                    __active_18765_nnz_18804 = glam_release!(__active_18765_nnz_18804, glam_args)
                                    if __active_18765_to_sparse_18803[]
                                        __active_18765_to_sparse_18803 = glam_release!(__active_18765_to_sparse_18803, glam_args)
                                        __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                                        __active_18765_alt_18798 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18765, 0), finch_size(_active_18765, 1), ))
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_728e2e9b10464cf9aa06cd8567a1a2cb(_active_18765, __D_bucket_18725_prev_18766, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_alt_18798, finch_size(_active_18765, 0), finch_size(_active_18765, 1))
                                    else
                                        __active_18765_to_sparse_18803 = glam_release!(__active_18765_to_sparse_18803, glam_args)
                                    end
                                else
                                    __active_18765_in_dense_18801 = glam_release!(__active_18765_in_dense_18801, glam_args)
                                    __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                                    __active_18765_alt_18798 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_68b9000924b64761bdcaf105d31b511c(_D_bucket_prev_18726, _D_bucket_18725, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_alt_18798, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1))
                                    __active_18765_stored_18805 = glam_dimension_size(__active_18765_alt_18798, 1)
                                    __active_18765_use_dense_18802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_18efcb8b081f40f18d08bd8cf053d3ac(__active_18765_stored_18805, __active_18765_alt_18798, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_use_dense_18802)
                                    __active_18765_stored_18805 = glam_release!(__active_18765_stored_18805, glam_args)
                                    if __active_18765_use_dense_18802[]
                                        _active_18765 = glam_release!(_active_18765, glam_args)
                                        _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1), ))
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_ab26e87234cc47e6843de3ee7a35439e(__active_18765_alt_18798, __D_bucket_18725_prev_18766, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1))
                                    end
                                end
                                __active_18765_in_dense_18801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_0e7750e482de43c8840da1d31fbdc9f8(__active_18765_use_dense_18802, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_dense_18801)
                                if __active_18765_use_dense_18802[]
                                    __active_18765_use_dense_18802 = glam_release!(__active_18765_use_dense_18802, glam_args)
                                    _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18765, 0), finch_size(_G_L_18731, 1), ))
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_prev_18726, _D_reached_18753, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_5b820e80ecde4f39a2967105562e5665(_active_18765, _D_bucket_18725, _D_bucket_prev_18726, _G_L_18731, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_reached_18753, finch_size(_active_18765, 0), finch_size(_active_18765, 1), finch_size(_G_L_18731, 1))
                                    _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                                else
                                    __active_18765_use_dense_18802 = glam_release!(__active_18765_use_dense_18802, glam_args)
                                    _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_18765_alt_18798, 0), finch_size(_G_L_18731, 1), ))
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_prev_18726, _D_reached_18753, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_1dcfdddeabdf40c2bb695c711e7fd72f(__active_18765_alt_18798, _D_bucket_18725, _D_bucket_prev_18726, _G_L_18731, __D_bucket_18725_prev_18766, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_reached_18753, finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1), finch_size(_G_L_18731, 1))
                                    _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                                end
                                _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_dfd3ce0bbfb44799992ffe23df115c4d(D, _D_reached_18753, _lo_18751, _hi_18752, _D_bucket_prev_18726, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _start_18724, _D_bucket_18725, _count_18750, _condition_18759, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                                _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                                _count_18750 = glam_release!(_count_18750, glam_args)
                            end
                            _condition_18759 = glam_release!(_condition_18759, glam_args)
                            break
                        end
                        _condition_18759 = glam_release!(_condition_18759, glam_args)
                        __active_18765_in_alt_18806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_alt_18806, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_ccab7f2a74d4481296d18c92d5695bee(__active_18765_in_dense_18801, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_alt_18806)
                        __active_18765_in_dense_18801 = glam_release!(__active_18765_in_dense_18801, glam_args)
                        _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                        _D_bucket_prev_18726 = glam_release!(_D_bucket_prev_18726, glam_args)
                        if __active_18765_in_alt_18806[]
                            __active_18765_in_alt_18806 = glam_release!(__active_18765_in_alt_18806, glam_args)
                            _active_18765 = glam_release!(_active_18765, glam_args)
                            _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1), ))
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_ee9933e66a5445c099f6439387aaf278(__active_18765_alt_18798, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1))
                            __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                        else
                            __active_18765_in_alt_18806 = glam_release!(__active_18765_in_alt_18806, glam_args)
                            __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                        end
                        break
                    end
                    _condition_18759 = glam_release!(_condition_18759, glam_args)
                    _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                    _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_18767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_18756 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_18749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18760, _delta_18723, _start_18724, D, ) = kernel_6fd650ee0b20421baedf3bdca7cf9606(D, _lo_18751, _hi_18752, __D_bucket_18725_prev_18766, _G_H_18734, _bucket_18748, _start_18724, _delta_18723, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_L_18731, _active_18765, _D_bucket_18725, _active_18767, _D_reached_heavy_18756, _remaining_18749, _condition_18760, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_18725_prev_18766, 0), finch_size(__D_bucket_18725_prev_18766, 1), finch_size(_G_H_18734, 1), finch_size(_active_18767, 0), finch_size(_active_18767, 1), finch_size(_D_reached_heavy_18756, 0), finch_size(_D_reached_heavy_18756, 1))
                    _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                    _D_reached_heavy_18756 = glam_release!(_D_reached_heavy_18756, glam_args)
                    _hi_18752 = glam_release!(_hi_18752, glam_args)
                    _lo_18751 = glam_release!(_lo_18751, glam_args)
                    _remaining_18749 = glam_release!(_remaining_18749, glam_args)
                    while _condition_18760[]
                        _condition_18760 = glam_release!(_condition_18760, glam_args)
                        _lo_18751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_18752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_7c5a13296b3e45edb5284ef005cd51f6(_start_18724, _bucket_18748, _delta_18723, D, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _lo_18751, _hi_18752, _D_bucket_18725, _count_18750, _condition_18759, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                        _count_18750 = glam_release!(_count_18750, glam_args)
                        while _condition_18759[]
                            _condition_18759 = glam_release!(_condition_18759, glam_args)
                            _D_bucket_prev_18726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                            _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), ))
                            _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_18799 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_18800 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_18726, _D_bucket_18725 = _D_bucket_18725, _D_bucket_prev_18726
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _init_arg_18799, _init_arg_18800, _lo_18751, _start_18724, D, ) = kernel_4a9346f6e229437f81ca30698336e962(_D_bucket_18725, _G_L_18731, D, _lo_18751, _hi_18752, _active_18765, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _active_18767, _bucket_18748, _delta_18723, _start_18724, _D_bucket_prev_18726, _D_reached_18753, _count_18750, _condition_18759, _init_arg_18799, _init_arg_18800, finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_L_18731, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1))
                            _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                            _count_18750 = glam_release!(_count_18750, glam_args)
                            __active_18765_alt_18798 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18799[]) * Int(_init_arg_18800[]))), Int(_init_arg_18800[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18799[]) + 1)), zeros(Bool, Int(_init_arg_18799[]) * Int(_init_arg_18800[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18799[])))
                            _init_arg_18799 = glam_release!(_init_arg_18799, glam_args)
                            _init_arg_18800 = glam_release!(_init_arg_18800, glam_args)
                            __active_18765_in_dense_18801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_c28473d3279b4d50803f11836fa4a534(__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_dense_18801)
                            while _condition_18759[]
                                _condition_18759 = glam_release!(_condition_18759, glam_args)
                                _active_18765 = glam_release!(_active_18765, glam_args)
                                _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_ba44d2e108bf4790852ef49aba80bafc(_D_bucket_prev_18726, _D_bucket_18725, _G_L_18731, D, _lo_18751, _hi_18752, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _active_18767, _bucket_18748, _delta_18723, _start_18724, _active_18765, _D_reached_18753, _count_18750, _condition_18759, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1), finch_size(_G_L_18731, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_18765, 0), finch_size(_active_18765, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1))
                                _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                                _count_18750 = glam_release!(_count_18750, glam_args)
                                while _condition_18759[]
                                    _condition_18759 = glam_release!(_condition_18759, glam_args)
                                    if __active_18765_in_dense_18801[]
                                        __active_18765_in_dense_18801 = glam_release!(__active_18765_in_dense_18801, glam_args)
                                        _active_18765 = glam_release!(_active_18765, glam_args)
                                        _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                        __active_18765_nnz_18804 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_18765_use_dense_18802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_18765_to_sparse_18803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_to_sparse_18803, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_1ed30ce521764dd88b19ff6184c154e9(_D_bucket_prev_18726, _D_bucket_18725, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, __active_18765_nnz_18804, __active_18765_use_dense_18802, __active_18765_to_sparse_18803, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), finch_size(_active_18765, 0), finch_size(_active_18765, 1))
                                        __active_18765_nnz_18804 = glam_release!(__active_18765_nnz_18804, glam_args)
                                        if __active_18765_to_sparse_18803[]
                                            __active_18765_to_sparse_18803 = glam_release!(__active_18765_to_sparse_18803, glam_args)
                                            __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                                            __active_18765_alt_18798 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18765, 0), finch_size(_active_18765, 1), ))
                                            (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_172ff79a0bd8496dbbcff3511b380018(_active_18765, __D_bucket_18725_prev_18766, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_alt_18798, finch_size(_active_18765, 0), finch_size(_active_18765, 1))
                                        else
                                            __active_18765_to_sparse_18803 = glam_release!(__active_18765_to_sparse_18803, glam_args)
                                        end
                                    else
                                        __active_18765_in_dense_18801 = glam_release!(__active_18765_in_dense_18801, glam_args)
                                        __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                                        __active_18765_alt_18798 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1), ))
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_f174ceeac7a342efb03e9ba692aab98a(_D_bucket_prev_18726, _D_bucket_18725, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_alt_18798, finch_size(_D_bucket_prev_18726, 0), finch_size(_D_bucket_prev_18726, 1))
                                        __active_18765_stored_18805 = glam_dimension_size(__active_18765_alt_18798, 1)
                                        __active_18765_use_dense_18802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_fcea82b4525044e4af05d321160e67f7(__active_18765_stored_18805, __active_18765_alt_18798, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_use_dense_18802)
                                        __active_18765_stored_18805 = glam_release!(__active_18765_stored_18805, glam_args)
                                        if __active_18765_use_dense_18802[]
                                            _active_18765 = glam_release!(_active_18765, glam_args)
                                            _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1), ))
                                            (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_17f966c6b6954fa39d508f465c5c6126(__active_18765_alt_18798, __D_bucket_18725_prev_18766, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1))
                                        end
                                    end
                                    __active_18765_in_dense_18801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18765_use_dense_18802, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_fd4b0ee20d6b454791464baac9592a68(__active_18765_use_dense_18802, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_dense_18801)
                                    if __active_18765_use_dense_18802[]
                                        __active_18765_use_dense_18802 = glam_release!(__active_18765_use_dense_18802, glam_args)
                                        _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18765, 0), finch_size(_G_L_18731, 1), ))
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_prev_18726, _D_reached_18753, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_dcb04ef495434f37937cbe940a71b70f(_active_18765, _D_bucket_18725, _D_bucket_prev_18726, _G_L_18731, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_reached_18753, finch_size(_active_18765, 0), finch_size(_active_18765, 1), finch_size(_G_L_18731, 1))
                                        _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                                    else
                                        __active_18765_use_dense_18802 = glam_release!(__active_18765_use_dense_18802, glam_args)
                                        _D_reached_18753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_18765_alt_18798, 0), finch_size(_G_L_18731, 1), ))
                                        (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_prev_18726, _D_reached_18753, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_db9788f8fe45407693566ab95c17485e(__active_18765_alt_18798, _D_bucket_18725, _D_bucket_prev_18726, _G_L_18731, __D_bucket_18725_prev_18766, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _D_reached_18753, finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1), finch_size(_G_L_18731, 1))
                                        _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                                    end
                                    _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_18750 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_18759 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _D_bucket_prev_18726, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18759, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_9453251e7b4d492a980fea3777621337(D, _D_reached_18753, _lo_18751, _hi_18752, _D_bucket_prev_18726, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_dense_18801, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, _D_bucket_18725, _count_18750, _condition_18759, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_18753, 0), finch_size(_D_reached_18753, 1), finch_size(_D_bucket_18725, 0), finch_size(_D_bucket_18725, 1))
                                    _D_reached_18753 = glam_release!(_D_reached_18753, glam_args)
                                    _count_18750 = glam_release!(_count_18750, glam_args)
                                end
                                _condition_18759 = glam_release!(_condition_18759, glam_args)
                                break
                            end
                            _condition_18759 = glam_release!(_condition_18759, glam_args)
                            __active_18765_in_alt_18806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18765_in_alt_18806, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_bed438267485466fbe072d76e381a3ce(__active_18765_in_dense_18801, __D_bucket_18725_prev_18766, __active_18765_alt_18798, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, __active_18765_in_alt_18806)
                            __active_18765_in_dense_18801 = glam_release!(__active_18765_in_dense_18801, glam_args)
                            _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                            _D_bucket_prev_18726 = glam_release!(_D_bucket_prev_18726, glam_args)
                            if __active_18765_in_alt_18806[]
                                __active_18765_in_alt_18806 = glam_release!(__active_18765_in_alt_18806, glam_args)
                                _active_18765 = glam_release!(_active_18765, glam_args)
                                _active_18765 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1), ))
                                (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, ) = kernel_1e2a456567a048f191a922532ffb47a3(__active_18765_alt_18798, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18767, _bucket_18748, _delta_18723, _hi_18752, _lo_18751, _start_18724, D, _active_18765, finch_size(__active_18765_alt_18798, 0), finch_size(__active_18765_alt_18798, 1))
                                __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                            else
                                __active_18765_in_alt_18806 = glam_release!(__active_18765_in_alt_18806, glam_args)
                                __active_18765_alt_18798 = glam_release!(__active_18765_alt_18798, glam_args)
                            end
                            break
                        end
                        _condition_18759 = glam_release!(_condition_18759, glam_args)
                        _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                        _D_bucket_18725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_51c4246bee1a4b2a820d15705a99cd6d(D, _lo_18751, _hi_18752, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, _D_bucket_18725, finch_size(D, 0), finch_size(D, 1))
                        _hi_18752 = glam_release!(_hi_18752, glam_args)
                        _lo_18751 = glam_release!(_lo_18751, glam_args)
                        if __active_18767_in_dense_18810[]
                            __active_18767_in_dense_18810 = glam_release!(__active_18767_in_dense_18810, glam_args)
                            _active_18767 = glam_release!(_active_18767, glam_args)
                            _active_18767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_18725_prev_18766, 0), finch_size(__D_bucket_18725_prev_18766, 1), ))
                            __active_18767_nnz_18813 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_18767_use_dense_18811 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_18767_to_sparse_18812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_to_sparse_18812, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_8d6377423ef740a5990f0aea22359021(__D_bucket_18725_prev_18766, _D_bucket_18725, __active_18767_alt_18807, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _start_18724, D, _active_18767, __active_18767_nnz_18813, __active_18767_use_dense_18811, __active_18767_to_sparse_18812, finch_size(__D_bucket_18725_prev_18766, 0), finch_size(__D_bucket_18725_prev_18766, 1), finch_size(_active_18767, 0), finch_size(_active_18767, 1))
                            __active_18767_nnz_18813 = glam_release!(__active_18767_nnz_18813, glam_args)
                            if __active_18767_to_sparse_18812[]
                                __active_18767_to_sparse_18812 = glam_release!(__active_18767_to_sparse_18812, glam_args)
                                __active_18767_alt_18807 = glam_release!(__active_18767_alt_18807, glam_args)
                                __active_18767_alt_18807 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18767, 0), finch_size(_active_18767, 1), ))
                                (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_f158decf029f48489dc95d1e107a7e67(_active_18767, __D_bucket_18725_prev_18766, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _start_18724, D, __active_18767_alt_18807, finch_size(_active_18767, 0), finch_size(_active_18767, 1))
                            else
                                __active_18767_to_sparse_18812 = glam_release!(__active_18767_to_sparse_18812, glam_args)
                            end
                        else
                            __active_18767_in_dense_18810 = glam_release!(__active_18767_in_dense_18810, glam_args)
                            __active_18767_alt_18807 = glam_release!(__active_18767_alt_18807, glam_args)
                            __active_18767_alt_18807 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_18725_prev_18766, 0), finch_size(__D_bucket_18725_prev_18766, 1), ))
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_274e35ec381b444da1fba80a304725d5(__D_bucket_18725_prev_18766, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, __active_18767_alt_18807, finch_size(__D_bucket_18725_prev_18766, 0), finch_size(__D_bucket_18725_prev_18766, 1))
                            __active_18767_stored_18814 = glam_dimension_size(__active_18767_alt_18807, 1)
                            __active_18767_use_dense_18811 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_fe95fa9176e049f1968b8da1c103ab6f(__active_18767_stored_18814, __active_18767_alt_18807, __D_bucket_18725_prev_18766, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, __active_18767_use_dense_18811)
                            __active_18767_stored_18814 = glam_release!(__active_18767_stored_18814, glam_args)
                            if __active_18767_use_dense_18811[]
                                _active_18767 = glam_release!(_active_18767, glam_args)
                                _active_18767 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18767_alt_18807, 0), finch_size(__active_18767_alt_18807, 1), ))
                                (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_c89e41fce5ce4dd982f10133e892db81(__active_18767_alt_18807, __D_bucket_18725_prev_18766, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _start_18724, D, _active_18767, finch_size(__active_18767_alt_18807, 0), finch_size(__active_18767_alt_18807, 1))
                            end
                        end
                        __active_18767_in_dense_18810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, __active_18767_use_dense_18811, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_93e2465f63ad40cb95a44c9e23eca28a(__active_18767_use_dense_18811, __D_bucket_18725_prev_18766, __active_18767_alt_18807, _D_bucket_18725, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, __active_18767_in_dense_18810)
                        if __active_18767_use_dense_18811[]
                            __active_18767_use_dense_18811 = glam_release!(__active_18767_use_dense_18811, glam_args)
                            _D_reached_heavy_18756 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18767, 0), finch_size(_G_H_18734, 1), ))
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_reached_heavy_18756, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_1cc21f464575481cb4fb8c2abdac82d4(_active_18767, _D_bucket_18725, __D_bucket_18725_prev_18766, _G_H_18734, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_L_18731, _active_18765, _bucket_18748, _delta_18723, _start_18724, D, _D_reached_heavy_18756, finch_size(_active_18767, 0), finch_size(_active_18767, 1), finch_size(_G_H_18734, 1))
                            _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                        else
                            __active_18767_use_dense_18811 = glam_release!(__active_18767_use_dense_18811, glam_args)
                            _D_reached_heavy_18756 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_18767_alt_18807, 0), finch_size(_G_H_18734, 1), ))
                            (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _D_reached_heavy_18756, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, ) = kernel_5cd17fa9fac04181a2b23c4b94ac5922(__active_18767_alt_18807, _D_bucket_18725, __D_bucket_18725_prev_18766, _G_H_18734, __active_18767_in_dense_18810, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _delta_18723, _start_18724, D, _D_reached_heavy_18756, finch_size(__active_18767_alt_18807, 0), finch_size(__active_18767_alt_18807, 1), finch_size(_G_H_18734, 1))
                            _D_bucket_18725 = glam_release!(_D_bucket_18725, glam_args)
                        end
                        _remaining_18749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_18760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _bucket_18748, _condition_18760, _delta_18723, _start_18724, D, ) = kernel_8afbe850e7284da49d543130a0e2c525(D, _D_reached_heavy_18756, _bucket_18748, _start_18724, _delta_18723, __D_bucket_18725_prev_18766, __active_18767_alt_18807, __active_18767_in_dense_18810, _G_H_18734, _G_L_18731, _active_18765, _active_18767, _remaining_18749, _condition_18760, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_18756, 0), finch_size(_D_reached_heavy_18756, 1))
                        _D_reached_heavy_18756 = glam_release!(_D_reached_heavy_18756, glam_args)
                        _remaining_18749 = glam_release!(_remaining_18749, glam_args)
                    end
                    _condition_18760 = glam_release!(_condition_18760, glam_args)
                    break
                end
                _condition_18760 = glam_release!(_condition_18760, glam_args)
                __active_18767_in_alt_18815 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_18767_in_alt_18815, D, ) = kernel_c00c68f1f2bc4e849d406849151e43fc(__active_18767_in_dense_18810, D, __active_18767_in_alt_18815)
                __D_bucket_18725_prev_18766 = glam_release!(__D_bucket_18725_prev_18766, glam_args)
                __active_18767_alt_18807 = glam_release!(__active_18767_alt_18807, glam_args)
                __active_18767_in_dense_18810 = glam_release!(__active_18767_in_dense_18810, glam_args)
                _G_H_18734 = glam_release!(_G_H_18734, glam_args)
                _G_L_18731 = glam_release!(_G_L_18731, glam_args)
                _active_18765 = glam_release!(_active_18765, glam_args)
                _active_18767 = glam_release!(_active_18767, glam_args)
                _bucket_18748 = glam_release!(_bucket_18748, glam_args)
                _delta_18723 = glam_release!(_delta_18723, glam_args)
                _start_18724 = glam_release!(_start_18724, glam_args)
                if __active_18767_in_alt_18815[]
                    __active_18767_in_alt_18815 = glam_release!(__active_18767_in_alt_18815, glam_args)
                else
                    __active_18767_in_alt_18815 = glam_release!(__active_18767_in_alt_18815, glam_args)
                end
                break
            end
            _condition_18760 = glam_release!(_condition_18760, glam_args)
            _G_H_18734 = glam_release!(_G_H_18734, glam_args)
            _G_L_18731 = glam_release!(_G_L_18731, glam_args)
            _bucket_18748 = glam_release!(_bucket_18748, glam_args)
            _delta_18723 = glam_release!(_delta_18723, glam_args)
            _start_18724 = glam_release!(_start_18724, glam_args)
        end
    else
        _condition_18763 = glam_release!(_condition_18763, glam_args)
        _changed_18843 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_18843, D, G, ) = kernel_9e7e1ad51ffb45b5affe0f7db2f0326e(D, G, _changed_18843)
        while _changed_18843[]
            _changed_18843 = glam_release!(_changed_18843, glam_args)
            _D_prev_18768 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_18778 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_18779 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_18768, _init_arg_18778, _init_arg_18779, D, G, ) = kernel_b0423a348841454b8a0c6160b834ff89(D, G, _D_prev_18768, _init_arg_18778, _init_arg_18779, finch_size(D, 0), finch_size(D, 1))
            _active_18769 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18778[]) * Int(_init_arg_18779[]))), Int(_init_arg_18779[])), Int(_init_arg_18778[])))
            _init_arg_18778 = glam_release!(_init_arg_18778, glam_args)
            _init_arg_18779 = glam_release!(_init_arg_18779, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_18817 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_18818 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_18768, _init_arg_18817, _init_arg_18818, D, G, ) = kernel_3a5f2647146f4db9a08e32993906e8ff(D, G, _active_18769, _D_prev_18768, D_new, _init_arg_18817, _init_arg_18818, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_18769 = glam_release!(_active_18769, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_18769_alt_18816 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18817[]) * Int(_init_arg_18818[]))), Int(_init_arg_18818[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18817[]) + 1)), zeros(Bool, Int(_init_arg_18817[]) * Int(_init_arg_18818[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18817[])))
            _init_arg_18817 = glam_release!(_init_arg_18817, glam_args)
            _init_arg_18818 = glam_release!(_init_arg_18818, glam_args)
            __active_18769_in_dense_18819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_18834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_18769_alt_18816, __active_18769_in_dense_18819, _D_prev_18768, _changed_18834, D, G, ) = kernel_6137333dae37405bb67a6f7d957a0729(__active_18769_alt_18816, _D_prev_18768, D, G, __active_18769_in_dense_18819, _changed_18834)
            while _changed_18834[]
                _changed_18834 = glam_release!(_changed_18834, glam_args)
                _active_18769 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), ))
                _changed_18825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_18769_alt_18816, __active_18769_in_dense_18819, _D_prev_18768, _active_18769, _changed_18825, D, G, ) = kernel_c73812899d4a4db596cea110399d582f(_D_prev_18768, D, G, __active_18769_alt_18816, __active_18769_in_dense_18819, _active_18769, D_new, _changed_18825, finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), finch_size(G, 1), finch_size(_active_18769, 0), finch_size(_active_18769, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                while _changed_18825[]
                    _changed_18825 = glam_release!(_changed_18825, glam_args)
                    __D_prev_18768_prev_18826 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), ))
                    (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_in_dense_18819, _D_prev_18768, _active_18769, D, G, ) = kernel_f823de4b823f4a6b9cabb1e1ff48071a(_D_prev_18768, __active_18769_alt_18816, __active_18769_in_dense_18819, _active_18769, D, G, __D_prev_18768_prev_18826, finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1))
                    if __active_18769_in_dense_18819[]
                        __active_18769_in_dense_18819 = glam_release!(__active_18769_in_dense_18819, glam_args)
                        _active_18769 = glam_release!(_active_18769, glam_args)
                        _active_18769 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), ))
                        __active_18769_nnz_18822 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_18769_use_dense_18820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_18769_to_sparse_18821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_to_sparse_18821, __active_18769_use_dense_18820, _D_prev_18768, _active_18769, D, G, ) = kernel_bf14bbd551ef410d9b9a749e6256ceea(_D_prev_18768, D, __D_prev_18768_prev_18826, __active_18769_alt_18816, G, _active_18769, __active_18769_nnz_18822, __active_18769_use_dense_18820, __active_18769_to_sparse_18821, finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), finch_size(_active_18769, 0), finch_size(_active_18769, 1))
                        __active_18769_nnz_18822 = glam_release!(__active_18769_nnz_18822, glam_args)
                        if __active_18769_to_sparse_18821[]
                            __active_18769_to_sparse_18821 = glam_release!(__active_18769_to_sparse_18821, glam_args)
                            __active_18769_alt_18816 = glam_release!(__active_18769_alt_18816, glam_args)
                            __active_18769_alt_18816 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_18769, 0), finch_size(_active_18769, 1), ))
                            (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_use_dense_18820, _D_prev_18768, _active_18769, D, G, ) = kernel_501527f505014da6825e0f785cb27c85(_active_18769, __D_prev_18768_prev_18826, __active_18769_use_dense_18820, _D_prev_18768, D, G, __active_18769_alt_18816, finch_size(_active_18769, 0), finch_size(_active_18769, 1))
                        else
                            __active_18769_to_sparse_18821 = glam_release!(__active_18769_to_sparse_18821, glam_args)
                        end
                    else
                        __active_18769_in_dense_18819 = glam_release!(__active_18769_in_dense_18819, glam_args)
                        __active_18769_alt_18816 = glam_release!(__active_18769_alt_18816, glam_args)
                        __active_18769_alt_18816 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1), ))
                        (__D_prev_18768_prev_18826, __active_18769_alt_18816, _D_prev_18768, _active_18769, D, G, ) = kernel_092b9d6f3455441d8ef991a291ba29cd(_D_prev_18768, D, __D_prev_18768_prev_18826, _active_18769, G, __active_18769_alt_18816, finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1))
                        __active_18769_stored_18823 = glam_dimension_size(__active_18769_alt_18816, 1)
                        __active_18769_use_dense_18820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_use_dense_18820, _D_prev_18768, _active_18769, D, G, ) = kernel_125d622ae2e646f097ad3ba4208b4171(__active_18769_stored_18823, __active_18769_alt_18816, __D_prev_18768_prev_18826, _D_prev_18768, _active_18769, D, G, __active_18769_use_dense_18820)
                        __active_18769_stored_18823 = glam_release!(__active_18769_stored_18823, glam_args)
                        if __active_18769_use_dense_18820[]
                            _active_18769 = glam_release!(_active_18769, glam_args)
                            _active_18769 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18769_alt_18816, 0), finch_size(__active_18769_alt_18816, 1), ))
                            (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_use_dense_18820, _D_prev_18768, _active_18769, D, G, ) = kernel_937c342384e24e1e8c93a9832447dec7(__active_18769_alt_18816, __D_prev_18768_prev_18826, __active_18769_use_dense_18820, _D_prev_18768, D, G, _active_18769, finch_size(__active_18769_alt_18816, 0), finch_size(__active_18769_alt_18816, 1))
                        end
                    end
                    __active_18769_in_dense_18819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_in_dense_18819, __active_18769_use_dense_18820, _D_prev_18768, _active_18769, D, G, ) = kernel_418c994e983649f9848e2a6e47a0756b(__active_18769_use_dense_18820, __D_prev_18768_prev_18826, __active_18769_alt_18816, _D_prev_18768, _active_18769, D, G, __active_18769_in_dense_18819)
                    if __active_18769_use_dense_18820[]
                        __active_18769_use_dense_18820 = glam_release!(__active_18769_use_dense_18820, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_18769, 0), finch_size(G, 1), ))
                        (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_in_dense_18819, _D_prev_18768, _active_18769, D, D_new, G, ) = kernel_3ae7049e47c24f788bd38fa5b63ce2df(_active_18769, D, _D_prev_18768, G, __D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_in_dense_18819, D_new, finch_size(_active_18769, 0), finch_size(_active_18769, 1), finch_size(G, 1))
                    else
                        __active_18769_use_dense_18820 = glam_release!(__active_18769_use_dense_18820, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18769_alt_18816, 0), finch_size(G, 1), ))
                        (__D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_in_dense_18819, _D_prev_18768, _active_18769, D, D_new, G, ) = kernel_7f49062a3d5e4b1dbdaead5076795b39(__active_18769_alt_18816, D, _D_prev_18768, G, __D_prev_18768_prev_18826, __active_18769_in_dense_18819, _active_18769, D_new, finch_size(__active_18769_alt_18816, 0), finch_size(__active_18769_alt_18816, 1), finch_size(G, 1))
                    end
                    __D_prev_18768_changed_18829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_18833 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_18825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_18769_alt_18816, __active_18769_in_dense_18819, _D_prev_18768, _active_18769, _changed_18825, D, G, ) = kernel_373720cf6e384a008c1360489275db97(D, D_new, _D_prev_18768, __D_prev_18768_prev_18826, __active_18769_alt_18816, __active_18769_in_dense_18819, _active_18769, G, __D_prev_18768_changed_18829, _D_changed_18833, _changed_18825, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_18768, 0), finch_size(_D_prev_18768, 1))
                    __D_prev_18768_changed_18829 = glam_release!(__D_prev_18768_changed_18829, glam_args)
                    __D_prev_18768_prev_18826 = glam_release!(__D_prev_18768_prev_18826, glam_args)
                    _D_changed_18833 = glam_release!(_D_changed_18833, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_18825 = glam_release!(_changed_18825, glam_args)
                break
            end
            _changed_18834 = glam_release!(_changed_18834, glam_args)
            __active_18769_in_alt_18824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_18769_in_alt_18824, D, ) = kernel_c00c68f1f2bc4e849d406849151e43fc(__active_18769_in_dense_18819, D, __active_18769_in_alt_18824)
            __active_18769_alt_18816 = glam_release!(__active_18769_alt_18816, glam_args)
            __active_18769_in_dense_18819 = glam_release!(__active_18769_in_dense_18819, glam_args)
            _D_prev_18768 = glam_release!(_D_prev_18768, glam_args)
            _active_18769 = glam_release!(_active_18769, glam_args)
            if __active_18769_in_alt_18824[]
                __active_18769_in_alt_18824 = glam_release!(__active_18769_in_alt_18824, glam_args)
            else
                __active_18769_in_alt_18824 = glam_release!(__active_18769_in_alt_18824, glam_args)
            end
            break
        end
        _changed_18843 = glam_release!(_changed_18843, glam_args)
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
