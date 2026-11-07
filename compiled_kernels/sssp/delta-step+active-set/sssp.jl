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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13023 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13023, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f6e2a64a29684ba4a5f6fad7e064d0a8(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13059 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13060, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_c6eb1486c69742b5beedc1bd38b17afc(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#13029 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#13025, #init_arg#13029, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_f54ffff9056e4e53b9b312335a018bd1(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4[] := finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13037 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13058 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13027, #condition#13058, #delta#13025, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_e8fcc33ee4e240fd9cbb65b692ae89b7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v11 = 1:v7
            for v12 = 1:v8
                v5[] &= Finch.or(isequal(v0[v12,v11],Inf),!((v1[] <= v0[v12,v11])))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 4
# arguments: #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13039 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13046 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13067 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#13038, #condition#13046, #delta#13025, #init_arg#13067, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d06fceff67fe4bf6a4094d36df5006da(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] := finch_size(v0,0)
        return v5,v7,v1,v8,v2,v3,v4
    end
end)

# block kernel 5
# arguments: #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13040 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13027, #active#13061, #bucket#13038, #condition#13045, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_3dbd6887869947ec96c6a7b26f7de983(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v11
            v8[v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v16] >= v6[]),(v3[v16] < v7[])),v3[v16],Inf)
        end
        v9 .= 0
        for v17 = 1:v15
            v9[] += !isequal(v8[v17],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 6
# arguments: #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13043 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#13040 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13045 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13073 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #condition#13045, #delta#13025, #hi#13042, #init_arg#13073, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2c5cf7077f1e4b15b765b20ff217ccd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v16
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v17
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v14
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13[] := finch_size(v5,0)
        return v0,v9,v5,v6,v12,v7,v4,v13,v3,v8,v2,v1
    end
end)

# block kernel 7
# arguments: ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13045 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_in_dense#13074 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13061_alt#13072, ##active#13061_in_dense#13074, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #condition#13045, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_123752d6faa14a41908a03ebe202a501(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_est#13076 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13061_use_dense#13075 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13061_alt#13072, ##active#13061_use_dense#13075, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3398a2d12488430f9995395b78d6051a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(finch_size(v0,0),finch_size(v1,0))
        v12[] := (v11[] > (0.1 * finch_size(v1,0)))
        return v0,v12,v2,v3,v1,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 9
# arguments: #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13061_use_dense#13075 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13061_alt#13072, ##active#13061_use_dense#13075, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_30b63952805c49648035d0664a623f46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            v11[v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19],v1[v19]),v1[v19],Inf)
        end
        return v2,v3,v1,v0,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13061_alt#13072, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_3065c991f70c4c45a95510aa4a5bb261(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v18 = 1:v11
            if !isequal(ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf),Inf)
                v10[v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf)
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: ##active#13061_stored#13077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_use_dense#13075 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13061_alt#13072, ##active#13061_use_dense#13075, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d057eab313fa4b6aab682fc9185bc3a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13061_use_dense#13075 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13061_alt#13072, ##active#13061_use_dense#13075, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_01c56fd245e24879a09d0a792c13101f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: ##active#13061_use_dense#13075 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_in_dense#13074 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13061_alt#13072, ##active#13061_in_dense#13074, ##active#13061_use_dense#13075, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_89d277c1aec24987b720d73a8e130a2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13061_in_dense#13074 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13043 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13061_alt#13072, ##active#13061_in_dense#13074, #D_bucket_prev#13028, #D_reached#13043, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_63db0b7e437c45f0a899780d3002e359(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 15
# arguments: ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_in_dense#13074 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13043 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13061_alt#13072, ##active#13061_in_dense#13074, #D_bucket_prev#13028, #D_reached#13043, #active#13061, #bucket#13038, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_46665e2bc256442e9610a96c9ede04ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13043 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#13041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13061_in_dense#13074 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13040 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13061_alt#13072, ##active#13061_in_dense#13074, #D_bucket#13027, #D_bucket_prev#13028, #active#13061, #bucket#13038, #condition#13045, #delta#13025, #hi#13042, #lo#13041, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_e8f2807e629e433e8635ae416666e6ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        for v23 = 1:v16
            v0[v23] <<min>>= v1[v23]
        end
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v2[]),(v0[v24] < v3[])),v0[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v22
            v13[] += !isequal(v12[v25],v4[v25])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 17
# arguments: ##active#13061_in_dense#13074 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13061_in_alt#13078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13061_alt#13072, ##active#13061_in_alt#13078, #active#13061, #bucket#13038, #delta#13025, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_04819842bdce4f2f8d92684d685dbc50(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 18
# arguments: ##active#13061_alt#13072 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #active#13061, #bucket#13038, #delta#13025, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_6e273c8345c14e1db36a34e83c9d560c(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v12 = 1:v7
            v6[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 19
# arguments: #bucket#13038 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13061 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13039 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#13061, #bucket#13038, #condition#13046, #delta#13025, #start#13026, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_8359d0126cb84f4b8f9bc0508d63166e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v6 .= 0
        for v12 = 1:v8
            v6[] += Finch.and((v1[v12] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v12],Inf))
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 20
# arguments: #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13048 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13057 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13034, #G_L#13031, #bucket#13047, #condition#13057, #delta#13025, #start#13026, D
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
    Finch.@finch_kernel function kernel_391ab49eac104458877afcb9ec943440(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 21
# arguments: #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13049 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13027, #G_H#13034, #G_L#13031, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_045474ebc7fe450d8acd6ac1c38c7f32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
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

# block kernel 22
# arguments: #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13069 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #bucket#13047, #delta#13025, #hi#13051, #init_arg#13069, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_7eae7d7d1e2d4f419ecdc361f00bda44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v10[] := finch_size(v0,0)
        return v0,v9,v1,v2,v3,v4,v5,v10,v6,v7,v8
    end
end)

# block kernel 23
# arguments: #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#13049 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13080 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #init_arg#13080, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v17 = 1
        v18 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d70a957cd06e40a8bf8a2bb4922d755b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
        v11 .= Inf
        for v24 = 1:v15
            if !isequal(v0[v24],Inf)
                for v25 = 1:v17
                    if !isequal((v0[v24] + v1[v25,v24]),Inf)
                        v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                    end
                end
            end
        end
        for v26 = 1:v23
            v2[v26] <<min>>= v11[v26]
        end
        v0 .= Inf
        for v27 = 1:v18
            v0[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v27] >= v3[]),(v2[v27] < v4[])),v2[v27],Inf)
        end
        v12 .= 0
        for v28 = 1:v15
            v12[] += !isequal(v0[v28],v5[v28])
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14[] := finch_size(v6,0)
        return v0,v5,v7,v1,v6,v8,v13,v9,v4,v14,v3,v10,v2
    end
end)

# block kernel 24
# arguments: ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13062_alt#13079, ##active#13062_in_dense#13081, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7c1db34737f4cdfadd7b5eba46bf60e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v13,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_est#13083 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13062_use_dense#13082 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13062_alt#13079, ##active#13062_use_dense#13082, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c2db49360cef48f3bd689f75b2bc0562(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(finch_size(v0,0),finch_size(v1,0))
        v13[] := (v12[] > (0.1 * finch_size(v1,0)))
        return v0,v13,v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_use_dense#13082 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13062_alt#13079, ##active#13062_use_dense#13082, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_6d679c6187d64b9da2a58ab99ed54e6b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v1[v22]),v1[v22],Inf)
        end
        return v2,v3,v1,v0,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 27
# arguments: #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13062_alt#13079, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_c263ed1598ba4f50b199f037bc97dc9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 28
# arguments: ##active#13062_stored#13084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_use_dense#13082 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13062_alt#13079, ##active#13062_use_dense#13082, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d1c644457df74a9b9273fe159b7610d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 29
# arguments: ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_use_dense#13082 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13062_alt#13079, ##active#13062_use_dense#13082, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_76db01ac4ef4408fa853f647752a3da8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 30
# arguments: ##active#13062_use_dense#13082 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13062_alt#13079, ##active#13062_in_dense#13081, ##active#13062_use_dense#13082, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cd6b83ab00a54942bb62ba07df2ade4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13062_alt#13079, ##active#13062_in_dense#13081, #D_bucket_prev#13028, #D_reached#13052, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d17b3413ae6b4ee6a2a0ad26e3b5566f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v2,v13,v6,v3,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13062_in_dense#13081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13062_alt#13079, ##active#13062_in_dense#13081, #D_bucket_prev#13028, #D_reached#13052, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ad1949e0a8cb4bedac4c303e0be2ccf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v0,v4,v2,v13,v5,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 33
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13079 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13049 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13062_alt#13079, ##active#13062_in_dense#13081, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_ca75b7b27619482aa84d1b32385a86a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
        for v26 = 1:v17
            v0[v26] <<min>>= v1[v26]
        end
        v13 .= Inf
        for v27 = 1:v16
            v13[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v27] >= v2[]),(v0[v27] < v3[])),v0[v27],Inf)
        end
        v14 .= 0
        for v28 = 1:v25
            v14[] += !isequal(v13[v28],v4[v28])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v5,v6,v13,v4,v7,v8,v9,v10,v15,v11,v3,v2,v12,v0
    end
end)

# block kernel 34
# arguments: ##active#13062_in_dense#13081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_alt#13085 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13062_in_alt#13085, #G_H#13034, #G_L#13031, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6f640e5bf7f94cd4b797275d8d77f182(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13070 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#13027_prev#13063, #D_bucket#13027, #G_H#13034, #G_L#13031, #bucket#13047, #delta#13025, #init_arg#13070, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d1bc2f690fec4a3b966823312c5ef0f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v8 .= Inf
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v18] >= v1[]),(v0[v18] < v2[])),v0[v18],Inf)
        end
        v9 .= Inf
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(Inf)>>= v8[v19]
        end
        v10[] := finch_size(v8,0)
        return v9,v8,v3,v4,v5,v6,v10,v7,v0
    end
end)

# block kernel 36
# arguments: #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13048 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13057 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13068 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#13027_prev#13063, #G_H#13034, #G_L#13031, #active#13064, #bucket#13047, #condition#13057, #delta#13025, #init_arg#13068, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v15 = 1
        v16 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a2506e704b144cf6a9c0b002c8893b1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
        v9 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v15
                    if !isequal((v0[v22] + v1[v23,v22]),Inf)
                        v9[v23] <<min>>= (v0[v22] + v1[v23,v22])
                    end
                end
            end
        end
        for v24 = 1:v21
            v2[v24] <<min>>= v9[v24]
        end
        v3[] += 1
        v10 .= 0
        for v25 = 1:v16
            v10[] += Finch.and((v2[v25] >= (v4[] + (v3[] * v5[]))),!isequal(v2[v25],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12[] := finch_size(v0,0)
        return v6,v1,v7,v8,v3,v11,v5,v12,v4,v2
    end
end)

# block kernel 37
# arguments: #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13057 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13094 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#13027_prev#13063, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13057, #delta#13025, #init_arg#13094, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4a871e1e00c340e19efedcd8fa6c69ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v4,v0,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 38
# arguments: ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13057 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_in_dense#13095 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_in_dense#13095, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13057, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_84ba65f7310843bd8162df6eae3ef4c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := true
        return v0,v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 39
# arguments: #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13049 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_394105cb22a14ffb83bda27805558629(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v25 = 1:v15
            v12[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v25] >= v10[]),(v3[v25] < v11[])),v3[v25],Inf)
        end
        v13 .= 0
        for v26 = 1:v24
            v13[] += !isequal(v12[v26],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v12,v6,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 40
# arguments: #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#13049 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13087 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #init_arg#13087, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
        v20 = 1
        v21 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_eabf90c31e954a37923672c2542dda32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v28,v29)
        v14 .= Inf
        for v30 = 1:v28
            if !isequal(v13[v30],Inf)
                for v31 = 1:v20
                    if !isequal((v13[v30] + v1[v31,v30]),Inf)
                        v14[v31] <<min>>= (v13[v30] + v1[v31,v30])
                    end
                end
            end
        end
        for v32 = 1:v29
            v2[v32] <<min>>= v14[v32]
        end
        v0 .= Inf
        for v33 = 1:v21
            v0[v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v33] >= v3[]),(v2[v33] < v4[])),v2[v33],Inf)
        end
        v15 .= 0
        for v34 = 1:v18
            v15[] += !isequal(v0[v34],v13[v34])
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17[] := finch_size(v5,0)
        return v6,v7,v0,v13,v8,v1,v5,v9,v10,v16,v11,v4,v17,v3,v12,v2
    end
end)

# block kernel 41
# arguments: ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_in_dense#13088, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_985b4831588b4f0b98f47b0154fe04dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 42
# arguments: ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_est#13090 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13062_use_dense#13089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_use_dense#13089, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e13c095c50804545b137d72cd31a12b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(finch_size(v0,0),finch_size(v1,0))
        v16[] := (v15[] > (0.1 * finch_size(v1,0)))
        return v2,v0,v16,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_use_dense#13089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_use_dense#13089, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_91b2c9bdb16d4b18a7d826c0ac7ccdf0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            v15[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf)
        end
        return v2,v3,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_534f309453844b82aa1cbe8cf7d838e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v27 = 1:v15
            if !isequal(ifelse(!isequal(v0[v27],v1[v27]),v1[v27],Inf),Inf)
                v14[v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27],v1[v27]),v1[v27],Inf)
            end
        end
        return v2,v14,v3,v1,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 45
# arguments: ##active#13062_stored#13091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_use_dense#13089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_use_dense#13089, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1713e18f999e4932911aab491e9e37fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_use_dense#13089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_use_dense#13089, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_a1a648e29e4f4cfea9df73a3f4b7e720(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            v15[v28] <<Finch.initwrite(Inf)>>= v0[v28]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: ##active#13062_use_dense#13089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_in_dense#13088, ##active#13062_use_dense#13089, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2fffd61967dd463fb229e6098a105431(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13088 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_in_dense#13088, ##active#13064_alt#13093, #D_bucket_prev#13028, #D_reached#13052, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_1f83031d7dcb434e9d9fa2c12782749b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                v2[v30] := v1[v30]
            end
        end
        v16 .= Inf
        for v31 = 1:v17
            if !isequal(v0[v31],Inf)
                for v32 = 1:v21
                    if !isequal((v0[v31] + v3[v32,v31]),Inf)
                        v16[v32] <<min>>= (v0[v31] + v3[v32,v31])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v2,v16,v8,v3,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13088 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_in_dense#13088, ##active#13064_alt#13093, #D_bucket_prev#13028, #D_reached#13052, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7a88ccb0f74e434e85201a7c682af738(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                v2[v30] := v1[v30]
            end
        end
        v16 .= Inf
        for v31 = 1:v17
            if !isequal(v0[v31],Inf)
                for v32 = 1:v21
                    if !isequal((v0[v31] + v3[v32,v31]),Inf)
                        v16[v32] <<min>>= (v0[v31] + v3[v32,v31])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v2,v16,v7,v3,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13052 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#13028 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_dense#13088 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13049 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13056 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_in_dense#13088, ##active#13064_alt#13093, #D_bucket#13027, #D_bucket_prev#13028, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13056, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_2e91293e17b347148a086272582a7dcd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        for v32 = 1:v20
            v0[v32] <<min>>= v1[v32]
        end
        v16 .= Inf
        for v33 = 1:v19
            v16[v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v33] >= v2[]),(v0[v33] < v3[])),v0[v33],Inf)
        end
        v17 .= 0
        for v34 = 1:v31
            v17[] += !isequal(v16[v34],v4[v34])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v16,v4,v9,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 51
# arguments: ##active#13062_in_dense#13088 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13062_in_alt#13092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13062_alt#13086, ##active#13062_in_alt#13092, ##active#13064_alt#13093, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e509efadf2a94e7a955a27f4c11fa853(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 52
# arguments: ##active#13062_alt#13086 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #hi#13051, #lo#13050, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_1040d7d0ac6643a692173adb15c5972b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v23 = 1:v13
            v12[v23] <<Finch.initwrite(Inf)>>= v0[v23]
        end
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_est#13097 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13064_use_dense#13096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_use_dense#13096, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_9b8ea6f6f01446f9865fc36b276985ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        for v25 = 1:v15
            v12[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v25] >= v1[]),(v0[v25] < v2[])),v0[v25],Inf)
        end
        v13[] := min(finch_size(v3,0),finch_size(v4,0))
        v14[] := (v13[] > (0.1 * finch_size(v4,0)))
        return v5,v3,v14,v12,v6,v7,v8,v4,v9,v10,v11,v0
    end
end)

# block kernel 54
# arguments: ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13064_use_dense#13096 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_use_dense#13096, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_d6678643620d43258e54817f14f986b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v1[v22]),v1[v22],Inf)
        end
        return v0,v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 55
# arguments: ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_0982ed98341d4a279eb1427162d223d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v21 = 1:v11
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 56
# arguments: ##active#13064_stored#13098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_use_dense#13096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_use_dense#13096, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6e2c6506d8fe4127af515282825e1e33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 57
# arguments: ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_use_dense#13096 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_use_dense#13096, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_c851c26c3835430597561b72ba2398b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 58
# arguments: ##active#13064_use_dense#13096 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_in_dense#13095 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_in_dense#13095, ##active#13064_use_dense#13096, #D_bucket#13027, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7b12327d4bc14158bb5c57c909e82207(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 59
# arguments: #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13064_in_dense#13095 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_in_dense#13095, #D_reached_heavy#13054, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_20cf95a6d725426d89e0a89a07d322fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v12[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v2,v4,v5,v12,v3,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 60
# arguments: ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13064_in_dense#13095 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_in_dense#13095, #D_reached_heavy#13054, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_0bb3e33a4ec349d197f9688464288011(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v12[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13047 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13026 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13027_prev#13063 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_alt#13093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13064_in_dense#13095 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13034 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13062 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13064 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#13048 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13057 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13027_prev#13063, ##active#13064_alt#13093, ##active#13064_in_dense#13095, #G_H#13034, #G_L#13031, #active#13062, #active#13064, #bucket#13047, #condition#13057, #delta#13025, #start#13026, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_75d629fd6c1e4b60a07ffe06ebc7be25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v24 = 1:v15
            v0[v24] <<min>>= v1[v24]
        end
        v2[] += 1
        v12 .= 0
        for v25 = 1:v14
            v12[] += Finch.and((v0[v25] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v25],Inf))
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v5,v6,v7,v8,v9,v10,v11,v2,v13,v4,v3,v0
    end
end)

# block kernel 62
# arguments: ##active#13064_in_dense#13095 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13064_in_alt#13099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13064_in_alt#13099, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_689e83b58ec44a5f9162ba8dad492504(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13114 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13114, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c3451cf9abb948a79a89dc2fce1fed23(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13071 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#13065, #init_arg#13071, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_da2a5b4f4ec34bdab2f56aa76e7431cf(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] := finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13101 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#13065, #active#13066, #init_arg#13101, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v8 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_309fdead5cb04ebd999ba1761b820d0e(v0,v1,v2,v3,v4,v5,v6,v8,v11)
        v4 .= Inf
        for v12 = 1:v6
            if !isequal(v0[v12],Inf)
                for v13 = 1:v8
                    v4[v13] <<min>>= (v0[v12] + v1[v13,v12])
                end
            end
        end
        for v14 = 1:v11
            v0[v14] <<min>>= v4[v14]
        end
        v5[] := finch_size(v2,0)
        return v3,v2,v5,v0,v1
    end
end)

# block kernel 66
# arguments: ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13066_in_dense#13102 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#13107 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13066_alt#13100, ##active#13066_in_dense#13102, #D_prev#13065, #active#13066, #changed#13107, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bd123630368945a39435d5a11d3083f3(v0,v1,v2,v3,v4,v5,v6)
        v5[] := true
        v6[] := true
        return v0,v5,v1,v2,v6,v3,v4
    end
end)

# block kernel 67
# arguments: #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_est#13104 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13066_use_dense#13103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_use_dense#13103, #D_prev#13065, #active#13066, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_fb2fb1c30a764592b5f82d87741468a0(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= Inf
        for v15 = 1:v8
            v5[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v6[] := min(finch_size(v1,0),finch_size(v2,0))
        v7[] := (v6[] > (0.1 * finch_size(v2,0)))
        return v5,v1,v7,v0,v2,v3,v4
    end
end)

# block kernel 68
# arguments: #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13066_use_dense#13103 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_use_dense#13103, #D_prev#13065, #active#13066, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_50ee01a4408e4c40a37b2f078ea3d2aa(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v14],v1[v14]),v1[v14],Inf)
        end
        return v2,v3,v4,v0,v6,v1,v5
    end
end)

# block kernel 69
# arguments: #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, #D_prev#13065, #active#13066, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_42b8a5f3a9cc4bfca2f8b53bd73b63a8(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            if !isequal(ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf),Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf)
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 70
# arguments: ##active#13066_stored#13105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13066_use_dense#13103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_use_dense#13103, #D_prev#13065, #active#13066, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1274d92bf41647bb9f3f4624cec6b26d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 71
# arguments: ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_use_dense#13103 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_use_dense#13103, #D_prev#13065, #active#13066, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_c8fef35d6ade4e6e89b65c839856e572(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 72
# arguments: ##active#13066_use_dense#13103 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13066_in_dense#13102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_in_dense#13102, ##active#13066_use_dense#13103, #D_prev#13065, #active#13066, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ae9d9c0322684f2dbee3487084dd11ea(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 73
# arguments: #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13066_in_dense#13102 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_in_dense#13102, #D_prev#13065, #active#13066, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7598afb2f515426fb318bb91130ef351(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 74
# arguments: ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_in_dense#13102 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#13065_prev#13108, ##active#13066_alt#13100, ##active#13066_in_dense#13102, #D_prev#13065, #active#13066, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_cbb2c3f646b94ef8b9249fc973930ef6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 75
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#13065_prev#13108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_alt#13100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13066_in_dense#13102 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13066 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#13065_changed#13110 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#13113 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#13107 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13066_alt#13100, ##active#13066_in_dense#13102, #D_prev#13065, #active#13066, #changed#13107, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_01446eb589124ee893c5f62e0b289051(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v19 = 1:v12
            v0[v19] <<min>>= v1[v19]
        end
        v8 .= false
        for v20 = 1:v13
            v8[] |= !isequal(v2[v20],v3[v20])
        end
        v9 .= false
        for v21 = 1:v11
            v9[] |= !isequal(v0[v21],v2[v21])
        end
        v10[] := Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 76
# arguments: ##active#13066_in_dense#13102 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13066_in_alt#13106 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13066_in_alt#13106, D
# reuses kernel_689e83b58ec44a5f9162ba8dad492504

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_13023, D, _ok_13059, _condition_13060, _delta_13025, _start_13026, _init_arg_13029, _D_bucket_13027, _ok_13037, _condition_13058, _bucket_13038, _remaining_13039, _condition_13046, _init_arg_13067, _active_13061, _lo_13041, _hi_13042, _count_13040, _condition_13045, _D_bucket_prev_13028, _D_reached_13043, _init_arg_13073, __active_13061_alt_13072, __active_13061_in_dense_13074, __active_13061_est_13076, __active_13061_use_dense_13075, __active_13061_stored_13077, __active_13061_in_alt_13078, _G_L_13031, _G_H_13034, _bucket_13047, _remaining_13048, _condition_13057, _lo_13050, _hi_13051, _count_13049, _condition_13056, _init_arg_13069, _active_13062, _D_reached_13052, _init_arg_13080, __active_13062_alt_13079, __active_13062_in_dense_13081, __active_13062_est_13083, __active_13062_use_dense_13082, __active_13062_stored_13084, __active_13062_in_alt_13085, __D_bucket_13027_prev_13063, _init_arg_13070, _active_13064, _D_reached_heavy_13054, _init_arg_13068, _init_arg_13094, __active_13064_alt_13093, __active_13064_in_dense_13095, _init_arg_13087, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13062_est_13090, __active_13062_use_dense_13089, __active_13062_stored_13091, __active_13062_in_alt_13092, __active_13064_est_13097, __active_13064_use_dense_13096, __active_13064_stored_13098, __active_13064_in_alt_13099, _changed_13114, _D_prev_13065, _init_arg_13071, _active_13066, D_new, _init_arg_13101, __active_13066_alt_13100, __active_13066_in_dense_13102, _changed_13107, __D_prev_13065_prev_13108, __active_13066_est_13104, __active_13066_use_dense_13103, __active_13066_stored_13105, __D_prev_13065_changed_13110, _D_changed_13113, __active_13066_in_alt_13106
    glam_args = (G, source, )
    _init_arg_13023 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13023, G, source, ) = kernel_f6e2a64a29684ba4a5f6fad7e064d0a8(G, source, _init_arg_13023)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13023[]))), Int(_init_arg_13023[])))
    _init_arg_13023 = glam_release!(_init_arg_13023, glam_args)
    _ok_13059 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_13060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_13060, D, G, ) = kernel_c6eb1486c69742b5beedc1bd38b17afc(D, source, G, _ok_13059, _condition_13060, finch_size(G, 0), finch_size(G, 1))
    _ok_13059 = glam_release!(_ok_13059, glam_args)
    if _condition_13060[]
        _condition_13060 = glam_release!(_condition_13060, glam_args)
        _delta_13025 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_13026 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_13029 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_13025, _init_arg_13029, _start_13026, D, G, ) = kernel_f54ffff9056e4e53b9b312335a018bd1(D, G, _delta_13025, _start_13026, _init_arg_13029, finch_size(D, 0))
        _D_bucket_13027 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13029[]))), Int(_init_arg_13029[])))
        _init_arg_13029 = glam_release!(_init_arg_13029, glam_args)
        _ok_13037 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_13058 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_13027, _condition_13058, _delta_13025, _start_13026, D, G, ) = kernel_e8fcc33ee4e240fd9cbb65b692ae89b7(G, _delta_13025, _D_bucket_13027, _start_13026, D, _ok_13037, _condition_13058, finch_size(G, 0), finch_size(G, 1))
        _ok_13037 = glam_release!(_ok_13037, glam_args)
        if _condition_13058[]
            _condition_13058 = glam_release!(_condition_13058, glam_args)
            _bucket_13038 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_13039 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_13046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_13067 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_13038, _condition_13046, _delta_13025, _init_arg_13067, _start_13026, D, G, ) = kernel_d06fceff67fe4bf6a4094d36df5006da(_D_bucket_13027, _delta_13025, _start_13026, D, G, _bucket_13038, _remaining_13039, _condition_13046, _init_arg_13067)
            _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
            _remaining_13039 = glam_release!(_remaining_13039, glam_args)
            _active_13061 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13067[]))), Int(_init_arg_13067[])))
            _init_arg_13067 = glam_release!(_init_arg_13067, glam_args)
            while _condition_13046[]
                _condition_13046 = glam_release!(_condition_13046, glam_args)
                _lo_13041 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_13042 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_13040 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13045 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_13027, _active_13061, _bucket_13038, _condition_13045, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_3dbd6887869947ec96c6a7b26f7de983(_start_13026, _bucket_13038, _delta_13025, D, _active_13061, G, _lo_13041, _hi_13042, _D_bucket_13027, _count_13040, _condition_13045, finch_size(D, 0), finch_size(_D_bucket_13027, 0))
                _count_13040 = glam_release!(_count_13040, glam_args)
                while _condition_13045[]
                    _condition_13045 = glam_release!(_condition_13045, glam_args)
                    _D_bucket_prev_13028 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13027, 0), ))
                    _D_reached_13043 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_13027, 0), ))
                    _count_13040 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_13045 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_13073 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_bucket_prev_13028, _D_bucket_13027 = _D_bucket_13027, _D_bucket_prev_13028
                    (_D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _condition_13045, _delta_13025, _hi_13042, _init_arg_13073, _lo_13041, _start_13026, D, G, ) = kernel_2c5cf7077f1e4b15b765b20ff217ccd1(_D_bucket_13027, G, D, _lo_13041, _hi_13042, _active_13061, _bucket_13038, _delta_13025, _start_13026, _D_bucket_prev_13028, _D_reached_13043, _count_13040, _condition_13045, _init_arg_13073, finch_size(_D_bucket_13027, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_13028, 0), finch_size(_D_reached_13043, 0))
                    _D_reached_13043 = glam_release!(_D_reached_13043, glam_args)
                    _count_13040 = glam_release!(_count_13040, glam_args)
                    __active_13061_alt_13072 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13073[]))), Int(_init_arg_13073[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13073[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_13073 = glam_release!(_init_arg_13073, glam_args)
                    __active_13061_in_dense_13074 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_13061_alt_13072, __active_13061_in_dense_13074, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _condition_13045, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_123752d6faa14a41908a03ebe202a501(__active_13061_alt_13072, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _condition_13045, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, __active_13061_in_dense_13074)
                    while _condition_13045[]
                        _condition_13045 = glam_release!(_condition_13045, glam_args)
                        __active_13061_est_13076 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_13061_use_dense_13075 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_13061_alt_13072, __active_13061_use_dense_13075, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_3398a2d12488430f9995395b78d6051a(__active_13061_alt_13072, _active_13061, _D_bucket_13027, _D_bucket_prev_13028, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, __active_13061_est_13076, __active_13061_use_dense_13075)
                        __active_13061_est_13076 = glam_release!(__active_13061_est_13076, glam_args)
                        __active_13061_in_dense_13074 = glam_release!(__active_13061_in_dense_13074, glam_args)
                        if __active_13061_use_dense_13075[]
                            _active_13061 = glam_release!(_active_13061, glam_args)
                            _active_13061 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_13028, 0), ))
                            (__active_13061_alt_13072, __active_13061_use_dense_13075, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_30b63952805c49648035d0664a623f46(_D_bucket_prev_13028, _D_bucket_13027, __active_13061_alt_13072, __active_13061_use_dense_13075, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, _active_13061, finch_size(_D_bucket_prev_13028, 0))
                        else
                            __active_13061_alt_13072 = glam_release!(__active_13061_alt_13072, glam_args)
                            __active_13061_alt_13072 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_13028, 0), ))
                            (__active_13061_alt_13072, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_3065c991f70c4c45a95510aa4a5bb261(_D_bucket_prev_13028, _D_bucket_13027, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, __active_13061_alt_13072, finch_size(_D_bucket_prev_13028, 0))
                            __active_13061_use_dense_13075 = glam_release!(__active_13061_use_dense_13075, glam_args)
                            __active_13061_stored_13077 = glam_dimension_size(__active_13061_alt_13072, 0)
                            __active_13061_use_dense_13075 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_13061_alt_13072, __active_13061_use_dense_13075, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_d057eab313fa4b6aab682fc9185bc3a9(__active_13061_stored_13077, __active_13061_alt_13072, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, __active_13061_use_dense_13075)
                            __active_13061_stored_13077 = glam_release!(__active_13061_stored_13077, glam_args)
                            if __active_13061_use_dense_13075[]
                                _active_13061 = glam_release!(_active_13061, glam_args)
                                _active_13061 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13061_alt_13072, 0), ))
                                (__active_13061_alt_13072, __active_13061_use_dense_13075, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_01c56fd245e24879a09d0a792c13101f(__active_13061_alt_13072, __active_13061_use_dense_13075, _D_bucket_13027, _D_bucket_prev_13028, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, _active_13061, finch_size(__active_13061_alt_13072, 0))
                            end
                        end
                        __active_13061_in_dense_13074 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_13061_alt_13072, __active_13061_in_dense_13074, __active_13061_use_dense_13075, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_89d277c1aec24987b720d73a8e130a2e(__active_13061_use_dense_13075, __active_13061_alt_13072, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, __active_13061_in_dense_13074)
                        if __active_13061_use_dense_13075[]
                            __active_13061_use_dense_13075 = glam_release!(__active_13061_use_dense_13075, glam_args)
                            _D_reached_13043 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__active_13061_alt_13072, __active_13061_in_dense_13074, _D_bucket_prev_13028, _D_reached_13043, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_63db0b7e437c45f0a899780d3002e359(_active_13061, _D_bucket_13027, _D_bucket_prev_13028, G, __active_13061_alt_13072, __active_13061_in_dense_13074, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, _D_reached_13043, finch_size(_active_13061, 0), finch_size(G, 1))
                            _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                        else
                            __active_13061_use_dense_13075 = glam_release!(__active_13061_use_dense_13075, glam_args)
                            _D_reached_13043 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__active_13061_alt_13072, __active_13061_in_dense_13074, _D_bucket_prev_13028, _D_reached_13043, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_46665e2bc256442e9610a96c9ede04ad(__active_13061_alt_13072, _D_bucket_13027, _D_bucket_prev_13028, G, __active_13061_in_dense_13074, _active_13061, _bucket_13038, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, _D_reached_13043, finch_size(__active_13061_alt_13072, 0), finch_size(G, 1))
                            _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                        end
                        _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_13040 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_13045 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_13061_alt_13072, __active_13061_in_dense_13074, _D_bucket_13027, _D_bucket_prev_13028, _active_13061, _bucket_13038, _condition_13045, _delta_13025, _hi_13042, _lo_13041, _start_13026, D, G, ) = kernel_e8f2807e629e433e8635ae416666e6ab(D, _D_reached_13043, _lo_13041, _hi_13042, _D_bucket_prev_13028, __active_13061_alt_13072, __active_13061_in_dense_13074, _active_13061, _bucket_13038, _delta_13025, _start_13026, G, _D_bucket_13027, _count_13040, _condition_13045, finch_size(D, 0), finch_size(_D_reached_13043, 0), finch_size(_D_bucket_13027, 0))
                        _D_reached_13043 = glam_release!(_D_reached_13043, glam_args)
                        _count_13040 = glam_release!(_count_13040, glam_args)
                    end
                    _condition_13045 = glam_release!(_condition_13045, glam_args)
                    __active_13061_in_alt_13078 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_13061_alt_13072, __active_13061_in_alt_13078, _active_13061, _bucket_13038, _delta_13025, _start_13026, D, G, ) = kernel_04819842bdce4f2f8d92684d685dbc50(__active_13061_in_dense_13074, __active_13061_alt_13072, _active_13061, _bucket_13038, _delta_13025, _start_13026, D, G, __active_13061_in_alt_13078)
                    __active_13061_in_dense_13074 = glam_release!(__active_13061_in_dense_13074, glam_args)
                    _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                    _D_bucket_prev_13028 = glam_release!(_D_bucket_prev_13028, glam_args)
                    _hi_13042 = glam_release!(_hi_13042, glam_args)
                    _lo_13041 = glam_release!(_lo_13041, glam_args)
                    if __active_13061_in_alt_13078[]
                        __active_13061_in_alt_13078 = glam_release!(__active_13061_in_alt_13078, glam_args)
                        _active_13061 = glam_release!(_active_13061, glam_args)
                        _active_13061 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13061_alt_13072, 0), ))
                        (_active_13061, _bucket_13038, _delta_13025, _start_13026, D, G, ) = kernel_6e273c8345c14e1db36a34e83c9d560c(__active_13061_alt_13072, _bucket_13038, _delta_13025, _start_13026, D, G, _active_13061, finch_size(__active_13061_alt_13072, 0))
                        __active_13061_alt_13072 = glam_release!(__active_13061_alt_13072, glam_args)
                    else
                        __active_13061_in_alt_13078 = glam_release!(__active_13061_in_alt_13078, glam_args)
                        __active_13061_alt_13072 = glam_release!(__active_13061_alt_13072, glam_args)
                    end
                    break
                end
                _condition_13045 = glam_release!(_condition_13045, glam_args)
                _remaining_13039 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13046 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_13061, _bucket_13038, _condition_13046, _delta_13025, _start_13026, D, G, ) = kernel_8359d0126cb84f4b8f9bc0508d63166e(_bucket_13038, D, _start_13026, _delta_13025, _active_13061, G, _remaining_13039, _condition_13046, finch_size(D, 0))
                _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                _hi_13042 = glam_release!(_hi_13042, glam_args)
                _lo_13041 = glam_release!(_lo_13041, glam_args)
                _remaining_13039 = glam_release!(_remaining_13039, glam_args)
            end
            _condition_13046 = glam_release!(_condition_13046, glam_args)
            _active_13061 = glam_release!(_active_13061, glam_args)
            _bucket_13038 = glam_release!(_bucket_13038, glam_args)
            _delta_13025 = glam_release!(_delta_13025, glam_args)
            _start_13026 = glam_release!(_start_13026, glam_args)
        else
            _condition_13058 = glam_release!(_condition_13058, glam_args)
            _G_L_13031 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13034 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13047 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_13048 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_13057 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_13034, _G_L_13031, _bucket_13047, _condition_13057, _delta_13025, _start_13026, D, ) = kernel_391ab49eac104458877afcb9ec943440(_delta_13025, G, _start_13026, D, _G_L_13031, _G_H_13034, _bucket_13047, _remaining_13048, _condition_13057, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
            _remaining_13048 = glam_release!(_remaining_13048, glam_args)
            while _condition_13057[]
                _condition_13057 = glam_release!(_condition_13057, glam_args)
                _lo_13050 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_13051 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_13049 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_13027, _G_H_13034, _G_L_13031, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_045474ebc7fe450d8acd6ac1c38c7f32(_start_13026, _bucket_13047, _delta_13025, D, _G_H_13034, _G_L_13031, _lo_13050, _hi_13051, _D_bucket_13027, _count_13049, _condition_13056, finch_size(D, 0), finch_size(_D_bucket_13027, 0))
                _count_13049 = glam_release!(_count_13049, glam_args)
                while _condition_13056[]
                    _condition_13056 = glam_release!(_condition_13056, glam_args)
                    _D_bucket_prev_13028 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13027, 0), ))
                    _init_arg_13069 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _init_arg_13069, _lo_13050, _start_13026, D, ) = kernel_7eae7d7d1e2d4f419ecdc361f00bda44(_D_bucket_13027, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _D_bucket_prev_13028, _init_arg_13069, finch_size(_D_bucket_13027, 0))
                    _active_13062 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13069[]))), Int(_init_arg_13069[])))
                    _init_arg_13069 = glam_release!(_init_arg_13069, glam_args)
                    _D_reached_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_13027, 0), ))
                    _count_13049 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_13056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_13080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _init_arg_13080, _lo_13050, _start_13026, D, ) = kernel_d70a957cd06e40a8bf8a2bb4922d755b(_D_bucket_13027, _G_L_13031, D, _lo_13050, _hi_13051, _D_bucket_prev_13028, _active_13062, _G_H_13034, _bucket_13047, _delta_13025, _start_13026, _D_reached_13052, _count_13049, _condition_13056, _init_arg_13080, finch_size(_D_bucket_13027, 0), finch_size(_G_L_13031, 1), finch_size(D, 0), finch_size(_D_reached_13052, 0))
                    _D_reached_13052 = glam_release!(_D_reached_13052, glam_args)
                    _count_13049 = glam_release!(_count_13049, glam_args)
                    __active_13062_alt_13079 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13080[]))), Int(_init_arg_13080[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13080[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_13080 = glam_release!(_init_arg_13080, glam_args)
                    __active_13062_in_dense_13081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_13062_alt_13079, __active_13062_in_dense_13081, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_b7c1db34737f4cdfadd7b5eba46bf60e(__active_13062_alt_13079, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_in_dense_13081)
                    while _condition_13056[]
                        _condition_13056 = glam_release!(_condition_13056, glam_args)
                        __active_13062_est_13083 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_13062_use_dense_13082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_13062_alt_13079, __active_13062_use_dense_13082, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_c2db49360cef48f3bd689f75b2bc0562(__active_13062_alt_13079, _active_13062, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_est_13083, __active_13062_use_dense_13082)
                        __active_13062_est_13083 = glam_release!(__active_13062_est_13083, glam_args)
                        __active_13062_in_dense_13081 = glam_release!(__active_13062_in_dense_13081, glam_args)
                        if __active_13062_use_dense_13082[]
                            _active_13062 = glam_release!(_active_13062, glam_args)
                            _active_13062 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_13028, 0), ))
                            (__active_13062_alt_13079, __active_13062_use_dense_13082, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_6d679c6187d64b9da2a58ab99ed54e6b(_D_bucket_prev_13028, _D_bucket_13027, __active_13062_alt_13079, __active_13062_use_dense_13082, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _active_13062, finch_size(_D_bucket_prev_13028, 0))
                        else
                            __active_13062_alt_13079 = glam_release!(__active_13062_alt_13079, glam_args)
                            __active_13062_alt_13079 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_13028, 0), ))
                            (__active_13062_alt_13079, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_c263ed1598ba4f50b199f037bc97dc9e(_D_bucket_prev_13028, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_alt_13079, finch_size(_D_bucket_prev_13028, 0))
                            __active_13062_use_dense_13082 = glam_release!(__active_13062_use_dense_13082, glam_args)
                            __active_13062_stored_13084 = glam_dimension_size(__active_13062_alt_13079, 0)
                            __active_13062_use_dense_13082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_13062_alt_13079, __active_13062_use_dense_13082, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_d1c644457df74a9b9273fe159b7610d2(__active_13062_stored_13084, __active_13062_alt_13079, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_use_dense_13082)
                            __active_13062_stored_13084 = glam_release!(__active_13062_stored_13084, glam_args)
                            if __active_13062_use_dense_13082[]
                                _active_13062 = glam_release!(_active_13062, glam_args)
                                _active_13062 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13062_alt_13079, 0), ))
                                (__active_13062_alt_13079, __active_13062_use_dense_13082, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_76db01ac4ef4408fa853f647752a3da8(__active_13062_alt_13079, __active_13062_use_dense_13082, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _active_13062, finch_size(__active_13062_alt_13079, 0))
                            end
                        end
                        __active_13062_in_dense_13081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_13062_alt_13079, __active_13062_in_dense_13081, __active_13062_use_dense_13082, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_cd6b83ab00a54942bb62ba07df2ade4f(__active_13062_use_dense_13082, __active_13062_alt_13079, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_in_dense_13081)
                        if __active_13062_use_dense_13082[]
                            __active_13062_use_dense_13082 = glam_release!(__active_13062_use_dense_13082, glam_args)
                            _D_reached_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13031, 1), ))
                            (__active_13062_alt_13079, __active_13062_in_dense_13081, _D_bucket_prev_13028, _D_reached_13052, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_d17b3413ae6b4ee6a2a0ad26e3b5566f(_active_13062, _D_bucket_13027, _D_bucket_prev_13028, _G_L_13031, __active_13062_alt_13079, __active_13062_in_dense_13081, _G_H_13034, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _D_reached_13052, finch_size(_active_13062, 0), finch_size(_G_L_13031, 1))
                            _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                        else
                            __active_13062_use_dense_13082 = glam_release!(__active_13062_use_dense_13082, glam_args)
                            _D_reached_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13031, 1), ))
                            (__active_13062_alt_13079, __active_13062_in_dense_13081, _D_bucket_prev_13028, _D_reached_13052, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_ad1949e0a8cb4bedac4c303e0be2ccf4(__active_13062_alt_13079, _D_bucket_13027, _D_bucket_prev_13028, _G_L_13031, __active_13062_in_dense_13081, _G_H_13034, _active_13062, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _D_reached_13052, finch_size(__active_13062_alt_13079, 0), finch_size(_G_L_13031, 1))
                            _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                        end
                        _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_13049 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_13056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_13062_alt_13079, __active_13062_in_dense_13081, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_ca75b7b27619482aa84d1b32385a86a9(D, _D_reached_13052, _lo_13050, _hi_13051, _D_bucket_prev_13028, __active_13062_alt_13079, __active_13062_in_dense_13081, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _start_13026, _D_bucket_13027, _count_13049, _condition_13056, finch_size(D, 0), finch_size(_D_reached_13052, 0), finch_size(_D_bucket_13027, 0))
                        _D_reached_13052 = glam_release!(_D_reached_13052, glam_args)
                        _count_13049 = glam_release!(_count_13049, glam_args)
                    end
                    _condition_13056 = glam_release!(_condition_13056, glam_args)
                    __active_13062_in_alt_13085 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_13062_in_alt_13085, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_6f640e5bf7f94cd4b797275d8d77f182(__active_13062_in_dense_13081, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_in_alt_13085)
                    __active_13062_alt_13079 = glam_release!(__active_13062_alt_13079, glam_args)
                    __active_13062_in_dense_13081 = glam_release!(__active_13062_in_dense_13081, glam_args)
                    _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                    _D_bucket_prev_13028 = glam_release!(_D_bucket_prev_13028, glam_args)
                    _active_13062 = glam_release!(_active_13062, glam_args)
                    if __active_13062_in_alt_13085[]
                        __active_13062_in_alt_13085 = glam_release!(__active_13062_in_alt_13085, glam_args)
                    else
                        __active_13062_in_alt_13085 = glam_release!(__active_13062_in_alt_13085, glam_args)
                    end
                    break
                end
                _condition_13056 = glam_release!(_condition_13056, glam_args)
                _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13027_prev_13063 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_13070 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_13027_prev_13063, _D_bucket_13027, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _init_arg_13070, _start_13026, D, ) = kernel_d1bc2f690fec4a3b966823312c5ef0f7(D, _lo_13050, _hi_13051, _G_H_13034, _G_L_13031, _bucket_13047, _delta_13025, _start_13026, _D_bucket_13027, __D_bucket_13027_prev_13063, _init_arg_13070, finch_size(D, 0), finch_size(_D_bucket_13027, 0))
                _hi_13051 = glam_release!(_hi_13051, glam_args)
                _lo_13050 = glam_release!(_lo_13050, glam_args)
                _active_13064 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13070[]))), Int(_init_arg_13070[])))
                _init_arg_13070 = glam_release!(_init_arg_13070, glam_args)
                _D_reached_heavy_13054 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13034, 1), ))
                _remaining_13048 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13057 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_13068 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_13027_prev_13063, _G_H_13034, _G_L_13031, _active_13064, _bucket_13047, _condition_13057, _delta_13025, _init_arg_13068, _start_13026, D, ) = kernel_a2506e704b144cf6a9c0b002c8893b1a(_D_bucket_13027, _G_H_13034, D, _bucket_13047, _start_13026, _delta_13025, __D_bucket_13027_prev_13063, _G_L_13031, _active_13064, _D_reached_heavy_13054, _remaining_13048, _condition_13057, _init_arg_13068, finch_size(_D_bucket_13027, 0), finch_size(_G_H_13034, 1), finch_size(D, 0), finch_size(_D_reached_heavy_13054, 0))
                _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                _D_reached_heavy_13054 = glam_release!(_D_reached_heavy_13054, glam_args)
                _remaining_13048 = glam_release!(_remaining_13048, glam_args)
                _active_13062 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13068[]))), Int(_init_arg_13068[])))
                _init_arg_13068 = glam_release!(_init_arg_13068, glam_args)
                _init_arg_13094 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_13027_prev_13063, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13057, _delta_13025, _init_arg_13094, _start_13026, D, ) = kernel_4a871e1e00c340e19efedcd8fa6c69ce(_active_13064, __D_bucket_13027_prev_13063, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _condition_13057, _delta_13025, _start_13026, D, _init_arg_13094)
                __active_13064_alt_13093 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13094[]))), Int(_init_arg_13094[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13094[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13094 = glam_release!(_init_arg_13094, glam_args)
                __active_13064_in_dense_13095 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_in_dense_13095, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13057, _delta_13025, _start_13026, D, ) = kernel_84ba65f7310843bd8162df6eae3ef4c4(__D_bucket_13027_prev_13063, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13057, _delta_13025, _start_13026, D, __active_13064_in_dense_13095)
                while _condition_13057[]
                    _condition_13057 = glam_release!(_condition_13057, glam_args)
                    _lo_13050 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_13051 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_13049 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_13056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_13027_prev_13063, __active_13064_alt_13093, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_394105cb22a14ffb83bda27805558629(_start_13026, _bucket_13047, _delta_13025, D, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _lo_13050, _hi_13051, _D_bucket_13027, _count_13049, _condition_13056, finch_size(D, 0), finch_size(_D_bucket_13027, 0))
                    __active_13064_in_dense_13095 = glam_release!(__active_13064_in_dense_13095, glam_args)
                    _count_13049 = glam_release!(_count_13049, glam_args)
                    while _condition_13056[]
                        _condition_13056 = glam_release!(_condition_13056, glam_args)
                        _D_bucket_prev_13028 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13027, 0), ))
                        _D_reached_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_13027, 0), ))
                        _count_13049 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_13056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_13087 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_13028, _D_bucket_13027 = _D_bucket_13027, _D_bucket_prev_13028
                        (__D_bucket_13027_prev_13063, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _init_arg_13087, _lo_13050, _start_13026, D, ) = kernel_eabf90c31e954a37923672c2542dda32(_D_bucket_13027, _G_L_13031, D, _lo_13050, _hi_13051, _active_13062, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _G_H_13034, _active_13064, _bucket_13047, _delta_13025, _start_13026, _D_bucket_prev_13028, _D_reached_13052, _count_13049, _condition_13056, _init_arg_13087, finch_size(_D_bucket_13027, 0), finch_size(_G_L_13031, 1), finch_size(D, 0), finch_size(_D_bucket_prev_13028, 0), finch_size(_D_reached_13052, 0))
                        _D_reached_13052 = glam_release!(_D_reached_13052, glam_args)
                        _count_13049 = glam_release!(_count_13049, glam_args)
                        __active_13062_alt_13086 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13087[]))), Int(_init_arg_13087[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13087[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_13087 = glam_release!(_init_arg_13087, glam_args)
                        __active_13062_in_dense_13088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_985b4831588b4f0b98f47b0154fe04dc(__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_in_dense_13088)
                        while _condition_13056[]
                            _condition_13056 = glam_release!(_condition_13056, glam_args)
                            __active_13062_est_13090 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_13062_use_dense_13089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_use_dense_13089, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_e13c095c50804545b137d72cd31a12b8(__active_13062_alt_13086, _active_13062, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_est_13090, __active_13062_use_dense_13089)
                            __active_13062_est_13090 = glam_release!(__active_13062_est_13090, glam_args)
                            __active_13062_in_dense_13088 = glam_release!(__active_13062_in_dense_13088, glam_args)
                            if __active_13062_use_dense_13089[]
                                _active_13062 = glam_release!(_active_13062, glam_args)
                                _active_13062 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_13028, 0), ))
                                (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_use_dense_13089, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_91b2c9bdb16d4b18a7d826c0ac7ccdf0(_D_bucket_prev_13028, _D_bucket_13027, __D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_use_dense_13089, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _active_13062, finch_size(_D_bucket_prev_13028, 0))
                            else
                                __active_13062_alt_13086 = glam_release!(__active_13062_alt_13086, glam_args)
                                __active_13062_alt_13086 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_13028, 0), ))
                                (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_534f309453844b82aa1cbe8cf7d838e1(_D_bucket_prev_13028, _D_bucket_13027, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_alt_13086, finch_size(_D_bucket_prev_13028, 0))
                                __active_13062_use_dense_13089 = glam_release!(__active_13062_use_dense_13089, glam_args)
                                __active_13062_stored_13091 = glam_dimension_size(__active_13062_alt_13086, 0)
                                __active_13062_use_dense_13089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_use_dense_13089, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_1713e18f999e4932911aab491e9e37fb(__active_13062_stored_13091, __active_13062_alt_13086, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_use_dense_13089)
                                __active_13062_stored_13091 = glam_release!(__active_13062_stored_13091, glam_args)
                                if __active_13062_use_dense_13089[]
                                    _active_13062 = glam_release!(_active_13062, glam_args)
                                    _active_13062 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13062_alt_13086, 0), ))
                                    (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_use_dense_13089, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_a1a648e29e4f4cfea9df73a3f4b7e720(__active_13062_alt_13086, __D_bucket_13027_prev_13063, __active_13062_use_dense_13089, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _active_13062, finch_size(__active_13062_alt_13086, 0))
                                end
                            end
                            __active_13062_in_dense_13088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13062_use_dense_13089, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_2fffd61967dd463fb229e6098a105431(__active_13062_use_dense_13089, __D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_in_dense_13088)
                            if __active_13062_use_dense_13089[]
                                __active_13062_use_dense_13089 = glam_release!(__active_13062_use_dense_13089, glam_args)
                                _D_reached_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13031, 1), ))
                                (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13064_alt_13093, _D_bucket_prev_13028, _D_reached_13052, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_1f83031d7dcb434e9d9fa2c12782749b(_active_13062, _D_bucket_13027, _D_bucket_prev_13028, _G_L_13031, __D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13064_alt_13093, _G_H_13034, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _D_reached_13052, finch_size(_active_13062, 0), finch_size(_G_L_13031, 1))
                                _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                            else
                                __active_13062_use_dense_13089 = glam_release!(__active_13062_use_dense_13089, glam_args)
                                _D_reached_13052 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13031, 1), ))
                                (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13064_alt_13093, _D_bucket_prev_13028, _D_reached_13052, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_7a88ccb0f74e434e85201a7c682af738(__active_13062_alt_13086, _D_bucket_13027, _D_bucket_prev_13028, _G_L_13031, __D_bucket_13027_prev_13063, __active_13062_in_dense_13088, __active_13064_alt_13093, _G_H_13034, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _D_reached_13052, finch_size(__active_13062_alt_13086, 0), finch_size(_G_L_13031, 1))
                                _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                            end
                            _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_13049 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_13056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13064_alt_13093, _D_bucket_13027, _D_bucket_prev_13028, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13056, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_2e91293e17b347148a086272582a7dcd(D, _D_reached_13052, _lo_13050, _hi_13051, _D_bucket_prev_13028, __D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_dense_13088, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, _D_bucket_13027, _count_13049, _condition_13056, finch_size(D, 0), finch_size(_D_reached_13052, 0), finch_size(_D_bucket_13027, 0))
                            _D_reached_13052 = glam_release!(_D_reached_13052, glam_args)
                            _count_13049 = glam_release!(_count_13049, glam_args)
                        end
                        _condition_13056 = glam_release!(_condition_13056, glam_args)
                        __active_13062_in_alt_13092 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13062_in_alt_13092, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_e509efadf2a94e7a955a27f4c11fa853(__active_13062_in_dense_13088, __D_bucket_13027_prev_13063, __active_13062_alt_13086, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, __active_13062_in_alt_13092)
                        __active_13062_in_dense_13088 = glam_release!(__active_13062_in_dense_13088, glam_args)
                        _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                        _D_bucket_prev_13028 = glam_release!(_D_bucket_prev_13028, glam_args)
                        if __active_13062_in_alt_13092[]
                            __active_13062_in_alt_13092 = glam_release!(__active_13062_in_alt_13092, glam_args)
                            _active_13062 = glam_release!(_active_13062, glam_args)
                            _active_13062 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13062_alt_13086, 0), ))
                            (__D_bucket_13027_prev_13063, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, ) = kernel_1040d7d0ac6643a692173adb15c5972b(__active_13062_alt_13086, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _G_H_13034, _G_L_13031, _active_13064, _bucket_13047, _delta_13025, _hi_13051, _lo_13050, _start_13026, D, _active_13062, finch_size(__active_13062_alt_13086, 0))
                            __active_13062_alt_13086 = glam_release!(__active_13062_alt_13086, glam_args)
                        else
                            __active_13062_in_alt_13092 = glam_release!(__active_13062_in_alt_13092, glam_args)
                            __active_13062_alt_13086 = glam_release!(__active_13062_alt_13086, glam_args)
                        end
                        break
                    end
                    _condition_13056 = glam_release!(_condition_13056, glam_args)
                    _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                    _D_bucket_13027 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __active_13064_est_13097 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_13064_use_dense_13096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_use_dense_13096, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_9b8ea6f6f01446f9865fc36b276985ab(D, _lo_13050, _hi_13051, __active_13064_alt_13093, _active_13064, __D_bucket_13027_prev_13063, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _start_13026, _D_bucket_13027, __active_13064_est_13097, __active_13064_use_dense_13096, finch_size(D, 0))
                    __active_13064_est_13097 = glam_release!(__active_13064_est_13097, glam_args)
                    _hi_13051 = glam_release!(_hi_13051, glam_args)
                    _lo_13050 = glam_release!(_lo_13050, glam_args)
                    if __active_13064_use_dense_13096[]
                        _active_13064 = glam_release!(_active_13064, glam_args)
                        _active_13064 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_13027_prev_13063, 0), ))
                        (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_use_dense_13096, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_d6678643620d43258e54817f14f986b0(__D_bucket_13027_prev_13063, _D_bucket_13027, __active_13064_alt_13093, __active_13064_use_dense_13096, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _start_13026, D, _active_13064, finch_size(__D_bucket_13027_prev_13063, 0))
                    else
                        __active_13064_alt_13093 = glam_release!(__active_13064_alt_13093, glam_args)
                        __active_13064_alt_13093 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13027_prev_13063, 0), ))
                        (__D_bucket_13027_prev_13063, __active_13064_alt_13093, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_0982ed98341d4a279eb1427162d223d5(__D_bucket_13027_prev_13063, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, __active_13064_alt_13093, finch_size(__D_bucket_13027_prev_13063, 0))
                        __active_13064_use_dense_13096 = glam_release!(__active_13064_use_dense_13096, glam_args)
                        __active_13064_stored_13098 = glam_dimension_size(__active_13064_alt_13093, 0)
                        __active_13064_use_dense_13096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_use_dense_13096, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_6e2c6506d8fe4127af515282825e1e33(__active_13064_stored_13098, __active_13064_alt_13093, __D_bucket_13027_prev_13063, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, __active_13064_use_dense_13096)
                        __active_13064_stored_13098 = glam_release!(__active_13064_stored_13098, glam_args)
                        if __active_13064_use_dense_13096[]
                            _active_13064 = glam_release!(_active_13064, glam_args)
                            _active_13064 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13064_alt_13093, 0), ))
                            (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_use_dense_13096, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_c851c26c3835430597561b72ba2398b1(__active_13064_alt_13093, __D_bucket_13027_prev_13063, __active_13064_use_dense_13096, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _start_13026, D, _active_13064, finch_size(__active_13064_alt_13093, 0))
                        end
                    end
                    __active_13064_in_dense_13095 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_in_dense_13095, __active_13064_use_dense_13096, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_7b12327d4bc14158bb5c57c909e82207(__active_13064_use_dense_13096, __D_bucket_13027_prev_13063, __active_13064_alt_13093, _D_bucket_13027, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, __active_13064_in_dense_13095)
                    if __active_13064_use_dense_13096[]
                        __active_13064_use_dense_13096 = glam_release!(__active_13064_use_dense_13096, glam_args)
                        _D_reached_heavy_13054 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13034, 1), ))
                        (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_in_dense_13095, _D_reached_heavy_13054, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_20cf95a6d725426d89e0a89a07d322fd(_active_13064, _D_bucket_13027, __D_bucket_13027_prev_13063, _G_H_13034, __active_13064_alt_13093, __active_13064_in_dense_13095, _G_L_13031, _active_13062, _bucket_13047, _delta_13025, _start_13026, D, _D_reached_heavy_13054, finch_size(_active_13064, 0), finch_size(_G_H_13034, 1))
                        _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                    else
                        __active_13064_use_dense_13096 = glam_release!(__active_13064_use_dense_13096, glam_args)
                        _D_reached_heavy_13054 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13034, 1), ))
                        (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_in_dense_13095, _D_reached_heavy_13054, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, ) = kernel_0bb3e33a4ec349d197f9688464288011(__active_13064_alt_13093, _D_bucket_13027, __D_bucket_13027_prev_13063, _G_H_13034, __active_13064_in_dense_13095, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _delta_13025, _start_13026, D, _D_reached_heavy_13054, finch_size(__active_13064_alt_13093, 0), finch_size(_G_H_13034, 1))
                        _D_bucket_13027 = glam_release!(_D_bucket_13027, glam_args)
                    end
                    _remaining_13048 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_13057 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_in_dense_13095, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _bucket_13047, _condition_13057, _delta_13025, _start_13026, D, ) = kernel_75d629fd6c1e4b60a07ffe06ebc7be25(D, _D_reached_heavy_13054, _bucket_13047, _start_13026, _delta_13025, __D_bucket_13027_prev_13063, __active_13064_alt_13093, __active_13064_in_dense_13095, _G_H_13034, _G_L_13031, _active_13062, _active_13064, _remaining_13048, _condition_13057, finch_size(D, 0), finch_size(_D_reached_heavy_13054, 0))
                    _D_reached_heavy_13054 = glam_release!(_D_reached_heavy_13054, glam_args)
                    _remaining_13048 = glam_release!(_remaining_13048, glam_args)
                end
                _condition_13057 = glam_release!(_condition_13057, glam_args)
                __active_13064_in_alt_13099 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_13064_in_alt_13099, D, ) = kernel_689e83b58ec44a5f9162ba8dad492504(__active_13064_in_dense_13095, D, __active_13064_in_alt_13099)
                __D_bucket_13027_prev_13063 = glam_release!(__D_bucket_13027_prev_13063, glam_args)
                __active_13064_alt_13093 = glam_release!(__active_13064_alt_13093, glam_args)
                __active_13064_in_dense_13095 = glam_release!(__active_13064_in_dense_13095, glam_args)
                _G_H_13034 = glam_release!(_G_H_13034, glam_args)
                _G_L_13031 = glam_release!(_G_L_13031, glam_args)
                _active_13062 = glam_release!(_active_13062, glam_args)
                _active_13064 = glam_release!(_active_13064, glam_args)
                _bucket_13047 = glam_release!(_bucket_13047, glam_args)
                _delta_13025 = glam_release!(_delta_13025, glam_args)
                _start_13026 = glam_release!(_start_13026, glam_args)
                if __active_13064_in_alt_13099[]
                    __active_13064_in_alt_13099 = glam_release!(__active_13064_in_alt_13099, glam_args)
                else
                    __active_13064_in_alt_13099 = glam_release!(__active_13064_in_alt_13099, glam_args)
                end
                break
            end
            _condition_13057 = glam_release!(_condition_13057, glam_args)
            _G_H_13034 = glam_release!(_G_H_13034, glam_args)
            _G_L_13031 = glam_release!(_G_L_13031, glam_args)
            _bucket_13047 = glam_release!(_bucket_13047, glam_args)
            _delta_13025 = glam_release!(_delta_13025, glam_args)
            _start_13026 = glam_release!(_start_13026, glam_args)
        end
    else
        _condition_13060 = glam_release!(_condition_13060, glam_args)
        _changed_13114 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_13114, D, G, ) = kernel_c3451cf9abb948a79a89dc2fce1fed23(D, G, _changed_13114)
        while _changed_13114[]
            _changed_13114 = glam_release!(_changed_13114, glam_args)
            _D_prev_13065 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_13071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_13065, _init_arg_13071, D, G, ) = kernel_da2a5b4f4ec34bdab2f56aa76e7431cf(D, G, _D_prev_13065, _init_arg_13071, finch_size(D, 0))
            _active_13066 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13071[]))), Int(_init_arg_13071[])))
            _init_arg_13071 = glam_release!(_init_arg_13071, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_13101 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_13065, _active_13066, _init_arg_13101, D, G, ) = kernel_309fdead5cb04ebd999ba1761b820d0e(D, G, _active_13066, _D_prev_13065, D_new, _init_arg_13101, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            __active_13066_alt_13100 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13101[]))), Int(_init_arg_13101[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13101[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13101 = glam_release!(_init_arg_13101, glam_args)
            __active_13066_in_dense_13102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_13107 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_13066_alt_13100, __active_13066_in_dense_13102, _D_prev_13065, _active_13066, _changed_13107, D, G, ) = kernel_bd123630368945a39435d5a11d3083f3(__active_13066_alt_13100, _D_prev_13065, _active_13066, D, G, __active_13066_in_dense_13102, _changed_13107)
            while _changed_13107[]
                _changed_13107 = glam_release!(_changed_13107, glam_args)
                __D_prev_13065_prev_13108 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_13065, 0), ))
                __active_13066_est_13104 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                __active_13066_use_dense_13103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_use_dense_13103, _D_prev_13065, _active_13066, D, G, ) = kernel_fb2fb1c30a764592b5f82d87741468a0(_D_prev_13065, __active_13066_alt_13100, _active_13066, D, G, __D_prev_13065_prev_13108, __active_13066_est_13104, __active_13066_use_dense_13103, finch_size(_D_prev_13065, 0))
                __active_13066_est_13104 = glam_release!(__active_13066_est_13104, glam_args)
                __active_13066_in_dense_13102 = glam_release!(__active_13066_in_dense_13102, glam_args)
                if __active_13066_use_dense_13103[]
                    _active_13066 = glam_release!(_active_13066, glam_args)
                    _active_13066 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_13065, 0), ))
                    (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_use_dense_13103, _D_prev_13065, _active_13066, D, G, ) = kernel_50ee01a4408e4c40a37b2f078ea3d2aa(_D_prev_13065, D, __D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_use_dense_13103, G, _active_13066, finch_size(_D_prev_13065, 0))
                else
                    __active_13066_alt_13100 = glam_release!(__active_13066_alt_13100, glam_args)
                    __active_13066_alt_13100 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_13065, 0), ))
                    (__D_prev_13065_prev_13108, __active_13066_alt_13100, _D_prev_13065, _active_13066, D, G, ) = kernel_42b8a5f3a9cc4bfca2f8b53bd73b63a8(_D_prev_13065, D, __D_prev_13065_prev_13108, _active_13066, G, __active_13066_alt_13100, finch_size(_D_prev_13065, 0))
                    __active_13066_use_dense_13103 = glam_release!(__active_13066_use_dense_13103, glam_args)
                    __active_13066_stored_13105 = glam_dimension_size(__active_13066_alt_13100, 0)
                    __active_13066_use_dense_13103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_use_dense_13103, _D_prev_13065, _active_13066, D, G, ) = kernel_1274d92bf41647bb9f3f4624cec6b26d(__active_13066_stored_13105, __active_13066_alt_13100, __D_prev_13065_prev_13108, _D_prev_13065, _active_13066, D, G, __active_13066_use_dense_13103)
                    __active_13066_stored_13105 = glam_release!(__active_13066_stored_13105, glam_args)
                    if __active_13066_use_dense_13103[]
                        _active_13066 = glam_release!(_active_13066, glam_args)
                        _active_13066 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13066_alt_13100, 0), ))
                        (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_use_dense_13103, _D_prev_13065, _active_13066, D, G, ) = kernel_c8fef35d6ade4e6e89b65c839856e572(__active_13066_alt_13100, __D_prev_13065_prev_13108, __active_13066_use_dense_13103, _D_prev_13065, D, G, _active_13066, finch_size(__active_13066_alt_13100, 0))
                    end
                end
                __active_13066_in_dense_13102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_in_dense_13102, __active_13066_use_dense_13103, _D_prev_13065, _active_13066, D, G, ) = kernel_ae9d9c0322684f2dbee3487084dd11ea(__active_13066_use_dense_13103, __D_prev_13065_prev_13108, __active_13066_alt_13100, _D_prev_13065, _active_13066, D, G, __active_13066_in_dense_13102)
                if __active_13066_use_dense_13103[]
                    __active_13066_use_dense_13103 = glam_release!(__active_13066_use_dense_13103, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_in_dense_13102, _D_prev_13065, _active_13066, D, D_new, G, ) = kernel_7598afb2f515426fb318bb91130ef351(_active_13066, D, _D_prev_13065, G, __D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_in_dense_13102, D_new, finch_size(_active_13066, 0), finch_size(G, 1))
                else
                    __active_13066_use_dense_13103 = glam_release!(__active_13066_use_dense_13103, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_in_dense_13102, _D_prev_13065, _active_13066, D, D_new, G, ) = kernel_cbb2c3f646b94ef8b9249fc973930ef6(__active_13066_alt_13100, D, _D_prev_13065, G, __D_prev_13065_prev_13108, __active_13066_in_dense_13102, _active_13066, D_new, finch_size(__active_13066_alt_13100, 0), finch_size(G, 1))
                end
                __D_prev_13065_changed_13110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_13113 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13107 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_13066_alt_13100, __active_13066_in_dense_13102, _D_prev_13065, _active_13066, _changed_13107, D, G, ) = kernel_01446eb589124ee893c5f62e0b289051(D, D_new, _D_prev_13065, __D_prev_13065_prev_13108, __active_13066_alt_13100, __active_13066_in_dense_13102, _active_13066, G, __D_prev_13065_changed_13110, _D_changed_13113, _changed_13107, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_13065, 0))
                __D_prev_13065_changed_13110 = glam_release!(__D_prev_13065_changed_13110, glam_args)
                __D_prev_13065_prev_13108 = glam_release!(__D_prev_13065_prev_13108, glam_args)
                _D_changed_13113 = glam_release!(_D_changed_13113, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_13107 = glam_release!(_changed_13107, glam_args)
            __active_13066_in_alt_13106 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_13066_in_alt_13106, D, ) = kernel_689e83b58ec44a5f9162ba8dad492504(__active_13066_in_dense_13102, D, __active_13066_in_alt_13106)
            __active_13066_alt_13100 = glam_release!(__active_13066_alt_13100, glam_args)
            __active_13066_in_dense_13102 = glam_release!(__active_13066_in_dense_13102, glam_args)
            _D_prev_13065 = glam_release!(_D_prev_13065, glam_args)
            _active_13066 = glam_release!(_active_13066, glam_args)
            if __active_13066_in_alt_13106[]
                __active_13066_in_alt_13106 = glam_release!(__active_13066_in_alt_13106, glam_args)
            else
                __active_13066_in_alt_13106 = glam_release!(__active_13066_in_alt_13106, glam_args)
            end
            break
        end
        _changed_13114 = glam_release!(_changed_13114, glam_args)
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
