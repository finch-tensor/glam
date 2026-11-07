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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14172 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14172, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0fa16b7689dd457183e76d1bf2b37e35(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#14208 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14209 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#14209, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_2b56f4fdd9b54cfeb4e6130cc0420b41(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#14178 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#14174, #init_arg#14178, #start#14175, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_1fc94937728c40c2bb5c5fcd5093bc85(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#14186 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14207 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14176, #condition#14207, #delta#14174, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_b1746eead35e49b8a5411add7546764d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14188 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14195 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14216 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#14187, #condition#14195, #delta#14174, #init_arg#14216, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_4ae0614ce7ef41e9a295346b4977bce3(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] := finch_size(v0,0)
        return v5,v7,v1,v8,v2,v3,v4
    end
end)

# block kernel 5
# arguments: #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14189 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14194 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14176, #active#14210, #bucket#14187, #condition#14194, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_15b583c69cf64edf890addfa43efe0e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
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
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14192 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14189 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14194 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14222 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #condition#14194, #delta#14174, #hi#14191, #init_arg#14222, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_f2dc057136a048189214f00d08cedde2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v19,v20)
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
# arguments: ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14194 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_in_dense#14223, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #condition#14194, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_76ccac98403a47d88411c757bbbaf725(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14192 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14189 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14194 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_in_dense#14223, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #condition#14194, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_1143c198b72e478faff6cd9fe6b43050(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v21,v22)
        v11 .= Inf
        for v23 = 1:v15
            v11[v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v23],v1[v23]),v1[v23],Inf)
        end
        for v24 = 1:v21
            if !isequal(v11[v24],Inf)
                v0[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v21
            if !isequal(v11[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v11[v25] + v2[v26,v25]),Inf)
                        v12[v26] <<min>>= (v11[v25] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v22
            v3[v27] <<min>>= v12[v27]
        end
        v1 .= Inf
        for v28 = 1:v19
            v1[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v28] >= v4[]),(v3[v28] < v5[])),v3[v28],Inf)
        end
        v13 .= 0
        for v29 = 1:v16
            v13[] += !isequal(v1[v29],v0[v29])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 9
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14210_nnz#14226 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14210_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14210_to_sparse#14225 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_to_sparse#14225, ##active#14210_use_dense#14224, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_bfe62ac3bb954a9dbabd5a9065af5150(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        v10 .= Inf
        for v21 = 1:v14
            v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
        end
        v11 .= 0
        for v22 = 1:v20
            v11[] += !isequal(v10[v22],Inf)
        end
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14210_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14210_alt#14221, ##active#14210_use_dense#14224, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_f01978990df54a2ca4b2767aef8d12af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14210_alt#14221, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_e873e1c9a159460a85be29df9ad252c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v18 = 1:v11
            if !isequal(ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf),Inf)
                v10[v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf)
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 12
# arguments: ##active#14210_stored#14227 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_use_dense#14224, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_028bb10c31b2452484ac24d81c32cc38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14210_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14210_alt#14221, ##active#14210_use_dense#14224, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_3b43f76d997d47d5b90041e1aa464130(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: ##active#14210_use_dense#14224 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_in_dense#14223, ##active#14210_use_dense#14224, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_251b0f4338c940ff8b2160a2c0f60239(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14192 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14210_alt#14221, ##active#14210_in_dense#14223, #D_bucket_prev#14177, #D_reached#14192, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_bdf30c519671427e8f8845bf0bae8829(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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

# block kernel 16
# arguments: ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14192 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14210_alt#14221, ##active#14210_in_dense#14223, #D_bucket_prev#14177, #D_reached#14192, #active#14210, #bucket#14187, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_8877aaa51ad44caf9d2966d981396fa9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14192 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#14190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14189 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14194 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_in_dense#14223, #D_bucket#14176, #D_bucket_prev#14177, #active#14210, #bucket#14187, #condition#14194, #delta#14174, #hi#14191, #lo#14190, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_ff5ebf8534954b67bf4d26a51494c18b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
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

# block kernel 18
# arguments: ##active#14210_in_dense#14223 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14210_in_alt#14228 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14210_alt#14221, ##active#14210_in_alt#14228, #active#14210, #bucket#14187, #delta#14174, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_3924cffa93c54f729e4b84fcd3a3a18e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 19
# arguments: ##active#14210_alt#14221 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #active#14210, #bucket#14187, #delta#14174, #start#14175, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_6d02019717484bdd8e2b91f499ab2acf(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v12 = 1:v7
            v6[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 20
# arguments: #bucket#14187 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14210 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#14188 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14195 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#14210, #bucket#14187, #condition#14195, #delta#14174, #start#14175, D, G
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
    Finch.@finch_kernel function kernel_c6ab9d16390e4b15a4b923401a8c6060(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

# block kernel 21
# arguments: #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#14183, #G_L#14180, #bucket#14196, #condition#14206, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_56432a4855984c348c820baed2615bf0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 22
# arguments: #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#14176, #G_H#14183, #G_L#14180, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_51ad4c31f4bd400d8bdeb29db61d07ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 23
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14218 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #bucket#14196, #delta#14174, #hi#14200, #init_arg#14218, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_e53680a778fc473f8b1dcfe7364ebf9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v10[] := finch_size(v0,0)
        return v0,v9,v1,v2,v3,v4,v5,v10,v6,v7,v8
    end
end)

# block kernel 24
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14230 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #init_arg#14230, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_73abd825d84143d099cd4bf0f9dfee77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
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
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v3,v10,v2
    end
end)

# block kernel 25
# arguments: ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_alt#14229, ##active#14211_in_dense#14231, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_43714d9b6f354f9b8c55da0f97f09397(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_alt#14229, ##active#14211_in_dense#14231, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_a96a218e96004fcdbeced80355ed970e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
        v12 .= Inf
        for v26 = 1:v16
            v12[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
        end
        for v27 = 1:v24
            if !isequal(v12[v27],Inf)
                v0[v27] := v1[v27]
            end
        end
        v13 .= Inf
        for v28 = 1:v24
            if !isequal(v12[v28],Inf)
                for v29 = 1:v19
                    if !isequal((v12[v28] + v2[v29,v28]),Inf)
                        v13[v29] <<min>>= (v12[v28] + v2[v29,v28])
                    end
                end
            end
        end
        for v30 = 1:v25
            v3[v30] <<min>>= v13[v30]
        end
        v1 .= Inf
        for v31 = 1:v20
            v1[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v31] >= v4[]),(v3[v31] < v5[])),v3[v31],Inf)
        end
        v14 .= 0
        for v32 = 1:v17
            v14[] += !isequal(v1[v32],v0[v32])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v6,v7,v1,v0,v8,v2,v12,v9,v15,v10,v5,v4,v11,v3
    end
end)

# block kernel 27
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_nnz#14234 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14211_use_dense#14232 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14211_to_sparse#14233 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_alt#14229, ##active#14211_to_sparse#14233, ##active#14211_use_dense#14232, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_b85fb91889e140b78b5da9e06c279a3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v11 .= Inf
        for v24 = 1:v15
            v11[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v12 .= 0
        for v25 = 1:v23
            v12[] += !isequal(v11[v25],Inf)
        end
        v13[] := (v12[] > (0.1 * finch_size(v11,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 28
# arguments: #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14232 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14211_alt#14229, ##active#14211_use_dense#14232, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_f32d14d3314e4a9faf4499af59359099(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 29
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14211_alt#14229, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_aaf91e185bb74db4b3cc8c75b2ce5047(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 30
# arguments: ##active#14211_stored#14235 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14232 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_alt#14229, ##active#14211_use_dense#14232, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_949e59305b9c46a5a886765fa35138e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14232 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14211_alt#14229, ##active#14211_use_dense#14232, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_a2db62e47254454bbb02a5504772dcd5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 32
# arguments: ##active#14211_use_dense#14232 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_alt#14229, ##active#14211_in_dense#14231, ##active#14211_use_dense#14232, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_c7f78baa6ca74daa899d4f7674211c23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 33
# arguments: #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14211_alt#14229, ##active#14211_in_dense#14231, #D_bucket_prev#14177, #D_reached#14201, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_1643186a40034d6f84d5ebaca1af6d42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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

# block kernel 34
# arguments: ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#14211_alt#14229, ##active#14211_in_dense#14231, #D_bucket_prev#14177, #D_reached#14201, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_0feec05407d641c1884a7021aad7422a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14229 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_alt#14229, ##active#14211_in_dense#14231, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_619f7e9c3921450f9bd60a4ba2ae1545(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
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

# block kernel 36
# arguments: ##active#14211_in_dense#14231 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_alt#14236 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14211_in_alt#14236, #G_H#14183, #G_L#14180, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
    Finch.@finch_kernel function kernel_d493c866b8cf4276a0d6d8f416bb1c38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14219 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#14176_prev#14212, #D_bucket#14176, #G_H#14183, #G_L#14180, #bucket#14196, #delta#14174, #init_arg#14219, #start#14175, D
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
    Finch.@finch_kernel function kernel_40a003bb2aa948b5861d2c58b3701331(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 38
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#14203 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#14197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14206 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14217 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#14176_prev#14212, #G_H#14183, #G_L#14180, #active#14213, #bucket#14196, #condition#14206, #delta#14174, #init_arg#14217, #start#14175, D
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
    Finch.@finch_kernel function kernel_f9d8a49a22614b5595d11d6eb2ce8c7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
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

# block kernel 39
# arguments: #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14206 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14246 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#14176_prev#14212, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14206, #delta#14174, #init_arg#14246, #start#14175, D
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
    Finch.@finch_kernel function kernel_2607c7696c8e4d33a8cc344af67311e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 40
# arguments: ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14206 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14206, #delta#14174, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d60ba0842d264d32b06d1d611d82deda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 41
# arguments: #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_313fc74a0cf641b4b086e36cd2bb29d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v24] >= v10[]),(v3[v24] < v11[])),v3[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v23
            v13[] += !isequal(v12[v25],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 42
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14238 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #init_arg#14238, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_994472459fea42bdb80c738c60bc73c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
        v14 .= Inf
        for v29 = 1:v27
            if !isequal(v13[v29],Inf)
                for v30 = 1:v20
                    if !isequal((v13[v29] + v1[v30,v29]),Inf)
                        v14[v30] <<min>>= (v13[v29] + v1[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v28
            v2[v31] <<min>>= v14[v31]
        end
        v0 .= Inf
        for v32 = 1:v21
            v0[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v32] >= v3[]),(v2[v32] < v4[])),v2[v32],Inf)
        end
        v15 .= 0
        for v33 = 1:v18
            v15[] += !isequal(v0[v33],v13[v33])
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17[] := finch_size(v5,0)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v3,v12,v2
    end
end)

# block kernel 43
# arguments: ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8ded1c47a49b48a6917af0c2012cb287(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_9b1fef9adf494357b13afb742fba6884(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        for v32 = 1:v29
            if !isequal(v15[v32],Inf)
                v0[v32] := v1[v32]
            end
        end
        v16 .= Inf
        for v33 = 1:v29
            if !isequal(v15[v33],Inf)
                for v34 = 1:v22
                    if !isequal((v15[v33] + v2[v34,v33]),Inf)
                        v16[v34] <<min>>= (v15[v33] + v2[v34,v33])
                    end
                end
            end
        end
        for v35 = 1:v30
            v3[v35] <<min>>= v16[v35]
        end
        v1 .= Inf
        for v36 = 1:v23
            v1[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v36] >= v4[]),(v3[v36] < v5[])),v3[v36],Inf)
        end
        v17 .= 0
        for v37 = 1:v20
            v17[] += !isequal(v1[v37],v0[v37])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v15,v12,v18,v13,v5,v4,v14,v3
    end
end)

# block kernel 45
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_nnz#14242 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14211_to_sparse#14241 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_to_sparse#14241, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_cb49e0b459a0471e89ab56ed90aeae53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
        v14 .= Inf
        for v29 = 1:v18
            v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v15 .= 0
        for v30 = 1:v28
            v15[] += !isequal(v14[v30],Inf)
        end
        v16[] := (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 46
# arguments: #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_aa36755d2c9e4261857c632d029ea61f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            if !isequal(v0[v27],Inf)
                v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_ecff1708ddb74c84bff68c8b10c8e63f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v26 = 1:v15
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf),Inf)
                v14[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 48
# arguments: ##active#14211_stored#14243 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2923c50529b945f3a755e7c34f630440(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_4b911339baf14ae0aa6a4946d81ad497(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 50
# arguments: ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ebb69801b81c4608b9205da837c93de6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket_prev#14177, #D_reached#14201, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7196cfd5694742b49e6aafe71278d19f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v2[v29] := v1[v29]
            end
        end
        v16 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                for v31 = 1:v21
                    if !isequal((v0[v30] + v3[v31,v30]),Inf)
                        v16[v31] <<min>>= (v0[v30] + v3[v31,v30])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v16,v9,v3,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket_prev#14177, #D_reached#14201, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
    Finch.@finch_kernel function kernel_6793d47e84bb43d69082d36962939572(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v2[v29] := v1[v29]
            end
        end
        v16 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                for v31 = 1:v21
                    if !isequal((v0[v30] + v3[v31,v30]),Inf)
                        v16[v31] <<min>>= (v0[v30] + v3[v31,v30])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v16,v8,v3,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_f69c26af8db34ec59e8f1f228c198c01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
        for v31 = 1:v20
            v0[v31] <<min>>= v1[v31]
        end
        v16 .= Inf
        for v32 = 1:v19
            v16[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32] >= v2[]),(v0[v32] < v3[])),v0[v32],Inf)
        end
        v17 .= 0
        for v33 = 1:v30
            v17[] += !isequal(v16[v33],v4[v33])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v9,v16,v4,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 54
# arguments: ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_alt#14244 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_alt#14244, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4b615b4bb0bd4e6c978eb1dcc92d349c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 55
# arguments: ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_87c4d27c5aca4b8786e0ea21abbe97c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 56
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#14203 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#14197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14206, #delta#14174, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_5aadf17adab64fcd8f6181dd6561ce6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
        v12 .= Inf
        for v28 = 1:v17
            v12[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v28] >= v1[]),(v0[v28] < v2[])),v0[v28],Inf)
        end
        v13 .= Inf
        for v29 = 1:v18
            v13[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v29],v12[v29]),v12[v29],Inf)
        end
        for v30 = 1:v26
            if !isequal(v13[v30],Inf)
                v3[v30] := v12[v30]
            end
        end
        v14 .= Inf
        for v31 = 1:v26
            if !isequal(v13[v31],Inf)
                for v32 = 1:v20
                    if !isequal((v13[v31] + v4[v32,v31]),Inf)
                        v14[v32] <<min>>= (v13[v31] + v4[v32,v31])
                    end
                end
            end
        end
        for v33 = 1:v27
            v0[v33] <<min>>= v14[v33]
        end
        v5[] += 1
        v15 .= 0
        for v34 = 1:v17
            v15[] += Finch.and((v0[v34] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v34],Inf))
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v3,v8,v9,v4,v10,v11,v13,v5,v16,v7,v6,v0
    end
end)

# block kernel 57
# arguments: #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_afd036fe044f414bbfd9151118d186ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        for v26 = 1:v16
            v13[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v26] >= v11[]),(v3[v26] < v12[])),v3[v26],Inf)
        end
        v14 .= 0
        for v27 = 1:v25
            v14[] += !isequal(v13[v27],Inf)
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v6,v13,v7,v8,v9,v10,v1,v15,v2,v12,v11,v0,v3
    end
end)

# block kernel 58
# arguments: #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14238 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #init_arg#14238, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
        v21 = 1
        v22 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_5b97082486884bc7a6f77a80cd780b55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
        v15 .= Inf
        for v31 = 1:v29
            if !isequal(v14[v31],Inf)
                for v32 = 1:v21
                    if !isequal((v14[v31] + v1[v32,v31]),Inf)
                        v15[v32] <<min>>= (v14[v31] + v1[v32,v31])
                    end
                end
            end
        end
        for v33 = 1:v30
            v2[v33] <<min>>= v15[v33]
        end
        v0 .= Inf
        for v34 = 1:v22
            v0[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v34] >= v3[]),(v2[v34] < v4[])),v2[v34],Inf)
        end
        v16 .= 0
        for v35 = 1:v19
            v16[] += !isequal(v0[v35],v14[v35])
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v18[] := finch_size(v5,0)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v3,v13,v2
    end
end)

# block kernel 59
# arguments: ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_df21d9a3d0b144efbb6bb46118ff88a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 60
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v23 = 1
        v24 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_3556ce1a486048ac9e00d8e2113bc350(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
        v16 .= Inf
        for v33 = 1:v20
            v16[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],v1[v33]),v1[v33],Inf)
        end
        for v34 = 1:v31
            if !isequal(v16[v34],Inf)
                v0[v34] := v1[v34]
            end
        end
        v17 .= Inf
        for v35 = 1:v31
            if !isequal(v16[v35],Inf)
                for v36 = 1:v23
                    if !isequal((v16[v35] + v2[v36,v35]),Inf)
                        v17[v36] <<min>>= (v16[v35] + v2[v36,v35])
                    end
                end
            end
        end
        for v37 = 1:v32
            v3[v37] <<min>>= v17[v37]
        end
        v1 .= Inf
        for v38 = 1:v24
            v1[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v38] >= v4[]),(v3[v38] < v5[])),v3[v38],Inf)
        end
        v18 .= 0
        for v39 = 1:v21
            v18[] += !isequal(v1[v39],v0[v39])
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v16,v12,v13,v19,v14,v5,v4,v15,v3
    end
end)

# block kernel 61
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_nnz#14242 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14211_to_sparse#14241 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_to_sparse#14241, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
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
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_cac257c8838440e4b5205ae4a4999771(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        v16 .= 0
        for v32 = 1:v30
            v16[] += !isequal(v15[v32],Inf)
        end
        v17[] := (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 62
# arguments: #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_f4e11aed4dc24b7e92363eea8463eb98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 63
# arguments: #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_d3893ab27cfd46b3b4ff12cf11428e52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            if !isequal(ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf),Inf)
                v15[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf)
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 64
# arguments: ##active#14211_stored#14243 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_44b70da7afb546a28c70aa5e6a460a73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 65
# arguments: ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_238514223c0b406382f56eed33af3a7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 66
# arguments: ##active#14211_use_dense#14240 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14211_use_dense#14240, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_75a8b99fa5e940c4927fc51ee98d5507(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 67
# arguments: #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket_prev#14177, #D_reached#14201, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_2fd58142b3854a849ffd1839ed5ac4e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        for v31 = 1:v18
            if !isequal(v0[v31],Inf)
                v2[v31] := v1[v31]
            end
        end
        v17 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],Inf)
                for v33 = 1:v22
                    if !isequal((v0[v32] + v3[v33,v32]),Inf)
                        v17[v33] <<min>>= (v0[v32] + v3[v33,v32])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 68
# arguments: ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket_prev#14177, #D_reached#14201, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_b8c6de2411a449f2989379bf290db4b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        for v31 = 1:v18
            if !isequal(v0[v31],Inf)
                v2[v31] := v1[v31]
            end
        end
        v17 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],Inf)
                for v33 = 1:v22
                    if !isequal((v0[v32] + v3[v33,v32]),Inf)
                        v17[v33] <<min>>= (v0[v32] + v3[v33,v32])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#14201 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#14177 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#14198 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_dense#14239, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #D_bucket_prev#14177, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14205, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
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
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_01248b694db345d59c7c4d7cdcdab10c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
        for v33 = 1:v21
            v0[v33] <<min>>= v1[v33]
        end
        v17 .= Inf
        for v34 = 1:v20
            v17[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v34] >= v2[]),(v0[v34] < v3[])),v0[v34],Inf)
        end
        v18 .= 0
        for v35 = 1:v32
            v18[] += !isequal(v17[v35],v4[v35])
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v5,v6,v7,v8,v9,v17,v4,v10,v11,v12,v13,v14,v19,v15,v3,v2,v16,v0
    end
end)

# block kernel 70
# arguments: ##active#14211_in_dense#14239 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14211_in_alt#14244 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14211_alt#14237, ##active#14211_in_alt#14244, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a587b5b0680e48989977a78dcbc8fbc3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 71
# arguments: ##active#14211_alt#14237 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #hi#14200, #lo#14199, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_e6f07d06af6d489aa199b5e9be616167(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 72
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_a6863d1900574ab4be65df800d3a9b0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v1[]),(v0[v24] < v2[])),v0[v24],Inf)
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 73
# arguments: ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_nnz#14250 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14213_use_dense#14248 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14213_to_sparse#14249 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_to_sparse#14249, ##active#14213_use_dense#14248, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_54ad28f0cd35438d99b5a40006ed0fb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
        v10 .= Inf
        for v24 = 1:v14
            v10[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v23
            v11[] += !isequal(v10[v25],Inf)
        end
        v12[] := (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 74
# arguments: #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_use_dense#14248 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_use_dense#14248, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_f13b536dbfa94c7b912dab1456d8f8bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 75
# arguments: ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_10e01a27e758472d971abd43e1e08689(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v21 = 1:v11
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 76
# arguments: ##active#14213_stored#14251 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_use_dense#14248 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_use_dense#14248, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_7b676ffaac2d4a4fa55e7d976d335081(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 77
# arguments: ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_use_dense#14248 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_use_dense#14248, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_0723969223e54560a5ad1b03eb8626cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 78
# arguments: ##active#14213_use_dense#14248 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, ##active#14213_use_dense#14248, #D_bucket#14176, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_14a7af71fe7046839a4c89c2d1681036(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 79
# arguments: #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#14203 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_reached_heavy#14203, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_ed07a02a5aa34d7fb5f75ec0e1fdc508(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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

# block kernel 80
# arguments: ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#14176 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#14203 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #D_reached_heavy#14203, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_c56e7a4938a4430faae20c240f106e1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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

# block kernel 81
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#14203 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#14196 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14175 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#14176_prev#14212 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_alt#14245 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#14183 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14180 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14211 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14213 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#14197 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#14176_prev#14212, ##active#14213_alt#14245, ##active#14213_in_dense#14247, #G_H#14183, #G_L#14180, #active#14211, #active#14213, #bucket#14196, #condition#14206, #delta#14174, #start#14175, D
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
    Finch.@finch_kernel function kernel_0bc9ec009fdd44889b13fbdb0daf592d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

# block kernel 82
# arguments: ##active#14213_in_dense#14247 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14213_in_alt#14252 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14213_in_alt#14252, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e38d8124b382449db4ca825ba58702e1(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14275 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#14275, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f7fb32b9d9fb45c8bddf1ffe0b6a9936(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14220 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#14214, #init_arg#14220, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_badf157ca1354a58a1e0bc02b2864ab4(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] := finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 85
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14254 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#14214, #init_arg#14254, D, G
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
    Finch.@finch_kernel function kernel_119b160454b14e778e7ac99e464b38a3(v0,v1,v2,v3,v4,v5,v6,v8,v11)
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
        return v3,v5,v0,v1
    end
end)

# block kernel 86
# arguments: ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#14268 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14215_alt#14253, ##active#14215_in_dense#14255, #D_prev#14214, #changed#14268, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0e483cd61bd5444ba4c94dd5c114071c(v0,v1,v2,v3,v4,v5)
        v4[] := true
        v5[] := true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 87
# arguments: #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14261 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14215_alt#14253, ##active#14215_in_dense#14255, #D_prev#14214, #active#14215, #changed#14261, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v11 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_db48d7397ca64976b43a573c975fde06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v11,v13,v14)
        v5 .= Inf
        for v15 = 1:v8
            v5[v15] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v15],v1[v15]),v1[v15],Inf)
        end
        for v16 = 1:v13
            if !isequal(v5[v16],Inf)
                v0[v16] := v1[v16]
            end
        end
        v6 .= Inf
        for v17 = 1:v13
            if !isequal(v5[v17],Inf)
                for v18 = 1:v11
                    v6[v18] <<min>>= (v5[v17] + v2[v18,v17])
                end
            end
        end
        for v19 = 1:v14
            v1[v19] <<min>>= v6[v19]
        end
        v7[] := true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 88
# arguments: #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_in_dense#14255, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_f3f68e502eae4098873a88c6407caac9(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 89
# arguments: #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_nnz#14258 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14215_use_dense#14256 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14215_to_sparse#14257 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_to_sparse#14257, ##active#14215_use_dense#14256, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_fde0fc3a363d4747b9a7c453cee08138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v5 .= Inf
        for v16 = 1:v9
            v5[v16] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v16],v1[v16]),v1[v16],Inf)
        end
        v6 .= 0
        for v17 = 1:v15
            v6[] += !isequal(v5[v17],Inf)
        end
        v7[] := (v6[] > (0.1 * finch_size(v5,0)))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 90
# arguments: #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_use_dense#14256 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_use_dense#14256, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_aa4554c05f81468f93775faac33a2619(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            if !isequal(v0[v14],Inf)
                v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 91
# arguments: #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_dbabda2038c84d0296e00cc65fd5ba05(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            if !isequal(ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf),Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf)
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 92
# arguments: ##active#14215_stored#14259 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14215_use_dense#14256 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_use_dense#14256, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5f662ac7e3f84240b183fb66a66fdf2e(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 93
# arguments: ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_use_dense#14256 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_use_dense#14256, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_b1333f1d048741b6a3134af8b6cd299a(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 94
# arguments: ##active#14215_use_dense#14256 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_in_dense#14255, ##active#14215_use_dense#14256, #D_prev#14214, #active#14215, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cc91873018224327986fb25cd698bb96(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 95
# arguments: #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_in_dense#14255, #D_prev#14214, #active#14215, D, D_new, G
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
    Finch.@finch_kernel function kernel_28ea62583cc346bcaff15c7f349b6aa0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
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

# block kernel 96
# arguments: ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#14214_prev#14262, ##active#14215_alt#14253, ##active#14215_in_dense#14255, #D_prev#14214, #active#14215, D, D_new, G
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
    Finch.@finch_kernel function kernel_df5afe2b5eb14da589346a7511bd390f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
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

# block kernel 97
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#14214 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14214_prev#14262 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_alt#14253 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14215 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#14214_changed#14264 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#14267 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#14261 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14215_alt#14253, ##active#14215_in_dense#14255, #D_prev#14214, #active#14215, #changed#14261, D, G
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
    Finch.@finch_kernel function kernel_3b34bfb72fe24dfcb89ce273fc9a2166(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 98
# arguments: ##active#14215_in_dense#14255 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14215_in_alt#14260 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14215_in_alt#14260, D
# reuses kernel_e38d8124b382449db4ca825ba58702e1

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
    local _init_arg_14172, D, _ok_14208, _condition_14209, _delta_14174, _start_14175, _init_arg_14178, _D_bucket_14176, _ok_14186, _condition_14207, _bucket_14187, _remaining_14188, _condition_14195, _init_arg_14216, _active_14210, _lo_14190, _hi_14191, _count_14189, _condition_14194, _D_bucket_prev_14177, _D_reached_14192, _init_arg_14222, __active_14210_alt_14221, __active_14210_in_dense_14223, __active_14210_nnz_14226, __active_14210_use_dense_14224, __active_14210_to_sparse_14225, __active_14210_stored_14227, __active_14210_in_alt_14228, _G_L_14180, _G_H_14183, _bucket_14196, _remaining_14197, _condition_14206, _lo_14199, _hi_14200, _count_14198, _condition_14205, _init_arg_14218, _active_14211, _D_reached_14201, _init_arg_14230, __active_14211_alt_14229, __active_14211_in_dense_14231, __active_14211_nnz_14234, __active_14211_use_dense_14232, __active_14211_to_sparse_14233, __active_14211_stored_14235, __active_14211_in_alt_14236, __D_bucket_14176_prev_14212, _init_arg_14219, _active_14213, _D_reached_heavy_14203, _init_arg_14217, _init_arg_14246, __active_14213_alt_14245, __active_14213_in_dense_14247, _init_arg_14238, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14211_nnz_14242, __active_14211_use_dense_14240, __active_14211_to_sparse_14241, __active_14211_stored_14243, __active_14211_in_alt_14244, __active_14213_nnz_14250, __active_14213_use_dense_14248, __active_14213_to_sparse_14249, __active_14213_stored_14251, __active_14213_in_alt_14252, _changed_14275, _D_prev_14214, _init_arg_14220, _active_14215, D_new, _init_arg_14254, __active_14215_alt_14253, __active_14215_in_dense_14255, _changed_14268, _changed_14261, __D_prev_14214_prev_14262, __active_14215_nnz_14258, __active_14215_use_dense_14256, __active_14215_to_sparse_14257, __active_14215_stored_14259, __D_prev_14214_changed_14264, _D_changed_14267, __active_14215_in_alt_14260
    glam_args = (G, source, )
    _init_arg_14172 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14172, G, source, ) = kernel_0fa16b7689dd457183e76d1bf2b37e35(G, source, _init_arg_14172)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14172[]))), Int(_init_arg_14172[])))
    _init_arg_14172 = glam_release!(_init_arg_14172, glam_args)
    _ok_14208 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_14209 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_14209, D, G, ) = kernel_2b56f4fdd9b54cfeb4e6130cc0420b41(D, source, G, _ok_14208, _condition_14209, finch_size(G, 0), finch_size(G, 1))
    _ok_14208 = glam_release!(_ok_14208, glam_args)
    if _condition_14209[]
        _condition_14209 = glam_release!(_condition_14209, glam_args)
        _delta_14174 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_14175 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_14178 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_14174, _init_arg_14178, _start_14175, D, G, ) = kernel_1fc94937728c40c2bb5c5fcd5093bc85(D, G, _delta_14174, _start_14175, _init_arg_14178, finch_size(D, 0))
        _D_bucket_14176 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14178[]))), Int(_init_arg_14178[])))
        _init_arg_14178 = glam_release!(_init_arg_14178, glam_args)
        _ok_14186 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_14207 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_14176, _condition_14207, _delta_14174, _start_14175, D, G, ) = kernel_b1746eead35e49b8a5411add7546764d(G, _delta_14174, _D_bucket_14176, _start_14175, D, _ok_14186, _condition_14207, finch_size(G, 0), finch_size(G, 1))
        _ok_14186 = glam_release!(_ok_14186, glam_args)
        if _condition_14207[]
            _condition_14207 = glam_release!(_condition_14207, glam_args)
            _bucket_14187 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_14188 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_14195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_14216 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_14187, _condition_14195, _delta_14174, _init_arg_14216, _start_14175, D, G, ) = kernel_4ae0614ce7ef41e9a295346b4977bce3(_D_bucket_14176, _delta_14174, _start_14175, D, G, _bucket_14187, _remaining_14188, _condition_14195, _init_arg_14216)
            _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
            _remaining_14188 = glam_release!(_remaining_14188, glam_args)
            _active_14210 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14216[]))), Int(_init_arg_14216[])))
            _init_arg_14216 = glam_release!(_init_arg_14216, glam_args)
            while _condition_14195[]
                _condition_14195 = glam_release!(_condition_14195, glam_args)
                _lo_14190 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14191 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_14189 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_14176, _active_14210, _bucket_14187, _condition_14194, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_15b583c69cf64edf890addfa43efe0e0(_start_14175, _bucket_14187, _delta_14174, D, _active_14210, G, _lo_14190, _hi_14191, _D_bucket_14176, _count_14189, _condition_14194, finch_size(D, 0), finch_size(_D_bucket_14176, 0))
                _count_14189 = glam_release!(_count_14189, glam_args)
                while _condition_14194[]
                    _condition_14194 = glam_release!(_condition_14194, glam_args)
                    _D_bucket_prev_14177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_14176, 0), ))
                    _D_reached_14192 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_14176, 0), ))
                    _count_14189 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_14194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_14222 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_bucket_prev_14177, _D_bucket_14176 = _D_bucket_14176, _D_bucket_prev_14177
                    (_D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _condition_14194, _delta_14174, _hi_14191, _init_arg_14222, _lo_14190, _start_14175, D, G, ) = kernel_f2dc057136a048189214f00d08cedde2(_D_bucket_14176, G, D, _lo_14190, _hi_14191, _active_14210, _bucket_14187, _delta_14174, _start_14175, _D_bucket_prev_14177, _D_reached_14192, _count_14189, _condition_14194, _init_arg_14222, finch_size(_D_bucket_14176, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_14177, 0), finch_size(_D_reached_14192, 0))
                    _D_reached_14192 = glam_release!(_D_reached_14192, glam_args)
                    _count_14189 = glam_release!(_count_14189, glam_args)
                    __active_14210_alt_14221 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14222[]))), Int(_init_arg_14222[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14222[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_14222 = glam_release!(_init_arg_14222, glam_args)
                    __active_14210_in_dense_14223 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_14210_alt_14221, __active_14210_in_dense_14223, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _condition_14194, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_76ccac98403a47d88411c757bbbaf725(__active_14210_alt_14221, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _condition_14194, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, __active_14210_in_dense_14223)
                    while _condition_14194[]
                        _condition_14194 = glam_release!(_condition_14194, glam_args)
                        _active_14210 = glam_release!(_active_14210, glam_args)
                        _active_14210 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                        _D_reached_14192 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                        _count_14189 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_14194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_14210_alt_14221, __active_14210_in_dense_14223, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _condition_14194, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_1143c198b72e478faff6cd9fe6b43050(_D_bucket_prev_14177, _D_bucket_14176, G, D, _lo_14190, _hi_14191, __active_14210_alt_14221, __active_14210_in_dense_14223, _bucket_14187, _delta_14174, _start_14175, _active_14210, _D_reached_14192, _count_14189, _condition_14194, finch_size(_D_bucket_prev_14177, 0), finch_size(_D_bucket_14176, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_active_14210, 0), finch_size(_D_reached_14192, 0))
                        _D_reached_14192 = glam_release!(_D_reached_14192, glam_args)
                        _count_14189 = glam_release!(_count_14189, glam_args)
                        while _condition_14194[]
                            _condition_14194 = glam_release!(_condition_14194, glam_args)
                            if __active_14210_in_dense_14223[]
                                __active_14210_in_dense_14223 = glam_release!(__active_14210_in_dense_14223, glam_args)
                                _active_14210 = glam_release!(_active_14210, glam_args)
                                _active_14210 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                                __active_14210_nnz_14226 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_14210_use_dense_14224 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_14210_to_sparse_14225 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_14210_alt_14221, __active_14210_to_sparse_14225, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_bfe62ac3bb954a9dbabd5a9065af5150(_D_bucket_prev_14177, _D_bucket_14176, __active_14210_alt_14221, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, _active_14210, __active_14210_nnz_14226, __active_14210_use_dense_14224, __active_14210_to_sparse_14225, finch_size(_D_bucket_prev_14177, 0), finch_size(_active_14210, 0))
                                __active_14210_nnz_14226 = glam_release!(__active_14210_nnz_14226, glam_args)
                                if __active_14210_to_sparse_14225[]
                                    __active_14210_to_sparse_14225 = glam_release!(__active_14210_to_sparse_14225, glam_args)
                                    __active_14210_alt_14221 = glam_release!(__active_14210_alt_14221, glam_args)
                                    __active_14210_alt_14221 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14210, 0), ))
                                    (__active_14210_alt_14221, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_f01978990df54a2ca4b2767aef8d12af(_active_14210, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, __active_14210_alt_14221, finch_size(_active_14210, 0))
                                else
                                    __active_14210_to_sparse_14225 = glam_release!(__active_14210_to_sparse_14225, glam_args)
                                end
                            else
                                __active_14210_in_dense_14223 = glam_release!(__active_14210_in_dense_14223, glam_args)
                                __active_14210_alt_14221 = glam_release!(__active_14210_alt_14221, glam_args)
                                __active_14210_alt_14221 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                                (__active_14210_alt_14221, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_e873e1c9a159460a85be29df9ad252c8(_D_bucket_prev_14177, _D_bucket_14176, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, __active_14210_alt_14221, finch_size(_D_bucket_prev_14177, 0))
                                __active_14210_stored_14227 = glam_dimension_size(__active_14210_alt_14221, 0)
                                __active_14210_use_dense_14224 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_14210_alt_14221, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_028bb10c31b2452484ac24d81c32cc38(__active_14210_stored_14227, __active_14210_alt_14221, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, __active_14210_use_dense_14224)
                                __active_14210_stored_14227 = glam_release!(__active_14210_stored_14227, glam_args)
                                if __active_14210_use_dense_14224[]
                                    _active_14210 = glam_release!(_active_14210, glam_args)
                                    _active_14210 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14210_alt_14221, 0), ))
                                    (__active_14210_alt_14221, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_3b43f76d997d47d5b90041e1aa464130(__active_14210_alt_14221, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, _active_14210, finch_size(__active_14210_alt_14221, 0))
                                end
                            end
                            __active_14210_in_dense_14223 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_14210_alt_14221, __active_14210_in_dense_14223, __active_14210_use_dense_14224, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_251b0f4338c940ff8b2160a2c0f60239(__active_14210_use_dense_14224, __active_14210_alt_14221, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, __active_14210_in_dense_14223)
                            if __active_14210_use_dense_14224[]
                                __active_14210_use_dense_14224 = glam_release!(__active_14210_use_dense_14224, glam_args)
                                _D_reached_14192 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_14210_alt_14221, __active_14210_in_dense_14223, _D_bucket_prev_14177, _D_reached_14192, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_bdf30c519671427e8f8845bf0bae8829(_active_14210, _D_bucket_14176, _D_bucket_prev_14177, G, __active_14210_alt_14221, __active_14210_in_dense_14223, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, _D_reached_14192, finch_size(_active_14210, 0), finch_size(G, 1))
                                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                            else
                                __active_14210_use_dense_14224 = glam_release!(__active_14210_use_dense_14224, glam_args)
                                _D_reached_14192 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_14210_alt_14221, __active_14210_in_dense_14223, _D_bucket_prev_14177, _D_reached_14192, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_8877aaa51ad44caf9d2966d981396fa9(__active_14210_alt_14221, _D_bucket_14176, _D_bucket_prev_14177, G, __active_14210_in_dense_14223, _active_14210, _bucket_14187, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, _D_reached_14192, finch_size(__active_14210_alt_14221, 0), finch_size(G, 1))
                                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                            end
                            _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_14189 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_14194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_14210_alt_14221, __active_14210_in_dense_14223, _D_bucket_14176, _D_bucket_prev_14177, _active_14210, _bucket_14187, _condition_14194, _delta_14174, _hi_14191, _lo_14190, _start_14175, D, G, ) = kernel_ff5ebf8534954b67bf4d26a51494c18b(D, _D_reached_14192, _lo_14190, _hi_14191, _D_bucket_prev_14177, __active_14210_alt_14221, __active_14210_in_dense_14223, _active_14210, _bucket_14187, _delta_14174, _start_14175, G, _D_bucket_14176, _count_14189, _condition_14194, finch_size(D, 0), finch_size(_D_reached_14192, 0), finch_size(_D_bucket_14176, 0))
                            _D_reached_14192 = glam_release!(_D_reached_14192, glam_args)
                            _count_14189 = glam_release!(_count_14189, glam_args)
                        end
                        _condition_14194 = glam_release!(_condition_14194, glam_args)
                        break
                    end
                    _condition_14194 = glam_release!(_condition_14194, glam_args)
                    __active_14210_in_alt_14228 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_14210_alt_14221, __active_14210_in_alt_14228, _active_14210, _bucket_14187, _delta_14174, _start_14175, D, G, ) = kernel_3924cffa93c54f729e4b84fcd3a3a18e(__active_14210_in_dense_14223, __active_14210_alt_14221, _active_14210, _bucket_14187, _delta_14174, _start_14175, D, G, __active_14210_in_alt_14228)
                    __active_14210_in_dense_14223 = glam_release!(__active_14210_in_dense_14223, glam_args)
                    _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                    _D_bucket_prev_14177 = glam_release!(_D_bucket_prev_14177, glam_args)
                    _hi_14191 = glam_release!(_hi_14191, glam_args)
                    _lo_14190 = glam_release!(_lo_14190, glam_args)
                    if __active_14210_in_alt_14228[]
                        __active_14210_in_alt_14228 = glam_release!(__active_14210_in_alt_14228, glam_args)
                        _active_14210 = glam_release!(_active_14210, glam_args)
                        _active_14210 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14210_alt_14221, 0), ))
                        (_active_14210, _bucket_14187, _delta_14174, _start_14175, D, G, ) = kernel_6d02019717484bdd8e2b91f499ab2acf(__active_14210_alt_14221, _bucket_14187, _delta_14174, _start_14175, D, G, _active_14210, finch_size(__active_14210_alt_14221, 0))
                        __active_14210_alt_14221 = glam_release!(__active_14210_alt_14221, glam_args)
                    else
                        __active_14210_in_alt_14228 = glam_release!(__active_14210_in_alt_14228, glam_args)
                        __active_14210_alt_14221 = glam_release!(__active_14210_alt_14221, glam_args)
                    end
                    break
                end
                _condition_14194 = glam_release!(_condition_14194, glam_args)
                _remaining_14188 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_14210, _bucket_14187, _condition_14195, _delta_14174, _start_14175, D, G, ) = kernel_c6ab9d16390e4b15a4b923401a8c6060(_bucket_14187, D, _start_14175, _delta_14174, _active_14210, G, _remaining_14188, _condition_14195, finch_size(D, 0))
                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                _hi_14191 = glam_release!(_hi_14191, glam_args)
                _lo_14190 = glam_release!(_lo_14190, glam_args)
                _remaining_14188 = glam_release!(_remaining_14188, glam_args)
            end
            _condition_14195 = glam_release!(_condition_14195, glam_args)
            _active_14210 = glam_release!(_active_14210, glam_args)
            _bucket_14187 = glam_release!(_bucket_14187, glam_args)
            _delta_14174 = glam_release!(_delta_14174, glam_args)
            _start_14175 = glam_release!(_start_14175, glam_args)
        else
            _condition_14207 = glam_release!(_condition_14207, glam_args)
            _G_L_14180 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_14183 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_14196 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_14197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_14206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_14183, _G_L_14180, _bucket_14196, _condition_14206, _delta_14174, _start_14175, D, ) = kernel_56432a4855984c348c820baed2615bf0(_delta_14174, G, _start_14175, D, _G_L_14180, _G_H_14183, _bucket_14196, _remaining_14197, _condition_14206, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
            _remaining_14197 = glam_release!(_remaining_14197, glam_args)
            while _condition_14206[]
                _condition_14206 = glam_release!(_condition_14206, glam_args)
                _lo_14199 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_14176, _G_H_14183, _G_L_14180, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_51ad4c31f4bd400d8bdeb29db61d07ef(_start_14175, _bucket_14196, _delta_14174, D, _G_H_14183, _G_L_14180, _lo_14199, _hi_14200, _D_bucket_14176, _count_14198, _condition_14205, finch_size(D, 0), finch_size(_D_bucket_14176, 0))
                _count_14198 = glam_release!(_count_14198, glam_args)
                while _condition_14205[]
                    _condition_14205 = glam_release!(_condition_14205, glam_args)
                    _D_bucket_prev_14177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_14176, 0), ))
                    _init_arg_14218 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _init_arg_14218, _lo_14199, _start_14175, D, ) = kernel_e53680a778fc473f8b1dcfe7364ebf9f(_D_bucket_14176, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_bucket_prev_14177, _init_arg_14218, finch_size(_D_bucket_14176, 0))
                    _active_14211 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14218[]))), Int(_init_arg_14218[])))
                    _init_arg_14218 = glam_release!(_init_arg_14218, glam_args)
                    _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_14176, 0), ))
                    _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_14230 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _init_arg_14230, _lo_14199, _start_14175, D, ) = kernel_73abd825d84143d099cd4bf0f9dfee77(_D_bucket_14176, _G_L_14180, D, _lo_14199, _hi_14200, _D_bucket_prev_14177, _active_14211, _G_H_14183, _bucket_14196, _delta_14174, _start_14175, _D_reached_14201, _count_14198, _condition_14205, _init_arg_14230, finch_size(_D_bucket_14176, 0), finch_size(_G_L_14180, 1), finch_size(D, 0), finch_size(_D_reached_14201, 0))
                    _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                    _active_14211 = glam_release!(_active_14211, glam_args)
                    _count_14198 = glam_release!(_count_14198, glam_args)
                    __active_14211_alt_14229 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14230[]))), Int(_init_arg_14230[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14230[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_14230 = glam_release!(_init_arg_14230, glam_args)
                    __active_14211_in_dense_14231 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_14211_alt_14229, __active_14211_in_dense_14231, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_43714d9b6f354f9b8c55da0f97f09397(__active_14211_alt_14229, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_dense_14231)
                    while _condition_14205[]
                        _condition_14205 = glam_release!(_condition_14205, glam_args)
                        _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                        _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                        _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_14211_alt_14229, __active_14211_in_dense_14231, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_a96a218e96004fcdbeced80355ed970e(_D_bucket_prev_14177, _D_bucket_14176, _G_L_14180, D, _lo_14199, _hi_14200, __active_14211_alt_14229, __active_14211_in_dense_14231, _G_H_14183, _bucket_14196, _delta_14174, _start_14175, _active_14211, _D_reached_14201, _count_14198, _condition_14205, finch_size(_D_bucket_prev_14177, 0), finch_size(_D_bucket_14176, 0), finch_size(_G_L_14180, 1), finch_size(D, 0), finch_size(_active_14211, 0), finch_size(_D_reached_14201, 0))
                        _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                        _count_14198 = glam_release!(_count_14198, glam_args)
                        while _condition_14205[]
                            _condition_14205 = glam_release!(_condition_14205, glam_args)
                            if __active_14211_in_dense_14231[]
                                __active_14211_in_dense_14231 = glam_release!(__active_14211_in_dense_14231, glam_args)
                                _active_14211 = glam_release!(_active_14211, glam_args)
                                _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                                __active_14211_nnz_14234 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_14211_use_dense_14232 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_14211_to_sparse_14233 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_14211_alt_14229, __active_14211_to_sparse_14233, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_b85fb91889e140b78b5da9e06c279a3e(_D_bucket_prev_14177, _D_bucket_14176, __active_14211_alt_14229, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, __active_14211_nnz_14234, __active_14211_use_dense_14232, __active_14211_to_sparse_14233, finch_size(_D_bucket_prev_14177, 0), finch_size(_active_14211, 0))
                                __active_14211_nnz_14234 = glam_release!(__active_14211_nnz_14234, glam_args)
                                if __active_14211_to_sparse_14233[]
                                    __active_14211_to_sparse_14233 = glam_release!(__active_14211_to_sparse_14233, glam_args)
                                    __active_14211_alt_14229 = glam_release!(__active_14211_alt_14229, glam_args)
                                    __active_14211_alt_14229 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14211, 0), ))
                                    (__active_14211_alt_14229, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_f32d14d3314e4a9faf4499af59359099(_active_14211, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_alt_14229, finch_size(_active_14211, 0))
                                else
                                    __active_14211_to_sparse_14233 = glam_release!(__active_14211_to_sparse_14233, glam_args)
                                end
                            else
                                __active_14211_in_dense_14231 = glam_release!(__active_14211_in_dense_14231, glam_args)
                                __active_14211_alt_14229 = glam_release!(__active_14211_alt_14229, glam_args)
                                __active_14211_alt_14229 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                                (__active_14211_alt_14229, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_aaf91e185bb74db4b3cc8c75b2ce5047(_D_bucket_prev_14177, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_alt_14229, finch_size(_D_bucket_prev_14177, 0))
                                __active_14211_stored_14235 = glam_dimension_size(__active_14211_alt_14229, 0)
                                __active_14211_use_dense_14232 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_14211_alt_14229, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_949e59305b9c46a5a886765fa35138e7(__active_14211_stored_14235, __active_14211_alt_14229, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_use_dense_14232)
                                __active_14211_stored_14235 = glam_release!(__active_14211_stored_14235, glam_args)
                                if __active_14211_use_dense_14232[]
                                    _active_14211 = glam_release!(_active_14211, glam_args)
                                    _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14211_alt_14229, 0), ))
                                    (__active_14211_alt_14229, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_a2db62e47254454bbb02a5504772dcd5(__active_14211_alt_14229, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, finch_size(__active_14211_alt_14229, 0))
                                end
                            end
                            __active_14211_in_dense_14231 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_14211_alt_14229, __active_14211_in_dense_14231, __active_14211_use_dense_14232, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_c7f78baa6ca74daa899d4f7674211c23(__active_14211_use_dense_14232, __active_14211_alt_14229, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_dense_14231)
                            if __active_14211_use_dense_14232[]
                                __active_14211_use_dense_14232 = glam_release!(__active_14211_use_dense_14232, glam_args)
                                _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14180, 1), ))
                                (__active_14211_alt_14229, __active_14211_in_dense_14231, _D_bucket_prev_14177, _D_reached_14201, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_1643186a40034d6f84d5ebaca1af6d42(_active_14211, _D_bucket_14176, _D_bucket_prev_14177, _G_L_14180, __active_14211_alt_14229, __active_14211_in_dense_14231, _G_H_14183, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_reached_14201, finch_size(_active_14211, 0), finch_size(_G_L_14180, 1))
                                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                            else
                                __active_14211_use_dense_14232 = glam_release!(__active_14211_use_dense_14232, glam_args)
                                _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14180, 1), ))
                                (__active_14211_alt_14229, __active_14211_in_dense_14231, _D_bucket_prev_14177, _D_reached_14201, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_0feec05407d641c1884a7021aad7422a(__active_14211_alt_14229, _D_bucket_14176, _D_bucket_prev_14177, _G_L_14180, __active_14211_in_dense_14231, _G_H_14183, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_reached_14201, finch_size(__active_14211_alt_14229, 0), finch_size(_G_L_14180, 1))
                                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                            end
                            _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_14211_alt_14229, __active_14211_in_dense_14231, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_619f7e9c3921450f9bd60a4ba2ae1545(D, _D_reached_14201, _lo_14199, _hi_14200, _D_bucket_prev_14177, __active_14211_alt_14229, __active_14211_in_dense_14231, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _start_14175, _D_bucket_14176, _count_14198, _condition_14205, finch_size(D, 0), finch_size(_D_reached_14201, 0), finch_size(_D_bucket_14176, 0))
                            _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                            _count_14198 = glam_release!(_count_14198, glam_args)
                        end
                        _condition_14205 = glam_release!(_condition_14205, glam_args)
                        break
                    end
                    _condition_14205 = glam_release!(_condition_14205, glam_args)
                    __active_14211_in_alt_14236 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_14211_in_alt_14236, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_d493c866b8cf4276a0d6d8f416bb1c38(__active_14211_in_dense_14231, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_alt_14236)
                    __active_14211_alt_14229 = glam_release!(__active_14211_alt_14229, glam_args)
                    __active_14211_in_dense_14231 = glam_release!(__active_14211_in_dense_14231, glam_args)
                    _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                    _D_bucket_prev_14177 = glam_release!(_D_bucket_prev_14177, glam_args)
                    _active_14211 = glam_release!(_active_14211, glam_args)
                    if __active_14211_in_alt_14236[]
                        __active_14211_in_alt_14236 = glam_release!(__active_14211_in_alt_14236, glam_args)
                    else
                        __active_14211_in_alt_14236 = glam_release!(__active_14211_in_alt_14236, glam_args)
                    end
                    break
                end
                _condition_14205 = glam_release!(_condition_14205, glam_args)
                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_14176_prev_14212 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_14219 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_14176_prev_14212, _D_bucket_14176, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _init_arg_14219, _start_14175, D, ) = kernel_40a003bb2aa948b5861d2c58b3701331(D, _lo_14199, _hi_14200, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _start_14175, _D_bucket_14176, __D_bucket_14176_prev_14212, _init_arg_14219, finch_size(D, 0), finch_size(_D_bucket_14176, 0))
                _hi_14200 = glam_release!(_hi_14200, glam_args)
                _lo_14199 = glam_release!(_lo_14199, glam_args)
                _active_14213 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14219[]))), Int(_init_arg_14219[])))
                _init_arg_14219 = glam_release!(_init_arg_14219, glam_args)
                _D_reached_heavy_14203 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_14183, 1), ))
                _remaining_14197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_14217 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_14176_prev_14212, _G_H_14183, _G_L_14180, _active_14213, _bucket_14196, _condition_14206, _delta_14174, _init_arg_14217, _start_14175, D, ) = kernel_f9d8a49a22614b5595d11d6eb2ce8c7a(_D_bucket_14176, _G_H_14183, D, _bucket_14196, _start_14175, _delta_14174, __D_bucket_14176_prev_14212, _G_L_14180, _active_14213, _D_reached_heavy_14203, _remaining_14197, _condition_14206, _init_arg_14217, finch_size(_D_bucket_14176, 0), finch_size(_G_H_14183, 1), finch_size(D, 0), finch_size(_D_reached_heavy_14203, 0))
                _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                _D_reached_heavy_14203 = glam_release!(_D_reached_heavy_14203, glam_args)
                _remaining_14197 = glam_release!(_remaining_14197, glam_args)
                _active_14211 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14217[]))), Int(_init_arg_14217[])))
                _init_arg_14217 = glam_release!(_init_arg_14217, glam_args)
                _init_arg_14246 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_14176_prev_14212, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14206, _delta_14174, _init_arg_14246, _start_14175, D, ) = kernel_2607c7696c8e4d33a8cc344af67311e2(_active_14213, __D_bucket_14176_prev_14212, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14206, _delta_14174, _start_14175, D, _init_arg_14246)
                _active_14213 = glam_release!(_active_14213, glam_args)
                __active_14213_alt_14245 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14246[]))), Int(_init_arg_14246[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14246[])), Finch.PlusOneVector(Int64[])))
                _init_arg_14246 = glam_release!(_init_arg_14246, glam_args)
                __active_14213_in_dense_14247 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14206, _delta_14174, _start_14175, D, ) = kernel_d60ba0842d264d32b06d1d611d82deda(__D_bucket_14176_prev_14212, __active_14213_alt_14245, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14206, _delta_14174, _start_14175, D, __active_14213_in_dense_14247)
                while _condition_14206[]
                    _condition_14206 = glam_release!(_condition_14206, glam_args)
                    _lo_14199 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_14200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_313fc74a0cf641b4b086e36cd2bb29d8(_start_14175, _bucket_14196, _delta_14174, D, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _lo_14199, _hi_14200, _D_bucket_14176, _count_14198, _condition_14205, finch_size(D, 0), finch_size(_D_bucket_14176, 0))
                    _count_14198 = glam_release!(_count_14198, glam_args)
                    while _condition_14205[]
                        _condition_14205 = glam_release!(_condition_14205, glam_args)
                        _D_bucket_prev_14177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_14176, 0), ))
                        _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_14176, 0), ))
                        _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_14238 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_14177, _D_bucket_14176 = _D_bucket_14176, _D_bucket_prev_14177
                        (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _init_arg_14238, _lo_14199, _start_14175, D, ) = kernel_994472459fea42bdb80c738c60bc73c9(_D_bucket_14176, _G_L_14180, D, _lo_14199, _hi_14200, _active_14211, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _bucket_14196, _delta_14174, _start_14175, _D_bucket_prev_14177, _D_reached_14201, _count_14198, _condition_14205, _init_arg_14238, finch_size(_D_bucket_14176, 0), finch_size(_G_L_14180, 1), finch_size(D, 0), finch_size(_D_bucket_prev_14177, 0), finch_size(_D_reached_14201, 0))
                        _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                        _count_14198 = glam_release!(_count_14198, glam_args)
                        __active_14211_alt_14237 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14238[]))), Int(_init_arg_14238[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14238[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_14238 = glam_release!(_init_arg_14238, glam_args)
                        __active_14211_in_dense_14239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_8ded1c47a49b48a6917af0c2012cb287(__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_dense_14239)
                        while _condition_14205[]
                            _condition_14205 = glam_release!(_condition_14205, glam_args)
                            _active_14211 = glam_release!(_active_14211, glam_args)
                            _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                            _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                            _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_9b1fef9adf494357b13afb742fba6884(_D_bucket_prev_14177, _D_bucket_14176, _G_L_14180, D, _lo_14199, _hi_14200, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _bucket_14196, _delta_14174, _start_14175, _active_14211, _D_reached_14201, _count_14198, _condition_14205, finch_size(_D_bucket_prev_14177, 0), finch_size(_D_bucket_14176, 0), finch_size(_G_L_14180, 1), finch_size(D, 0), finch_size(_active_14211, 0), finch_size(_D_reached_14201, 0))
                            _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                            _count_14198 = glam_release!(_count_14198, glam_args)
                            while _condition_14205[]
                                _condition_14205 = glam_release!(_condition_14205, glam_args)
                                if __active_14211_in_dense_14239[]
                                    __active_14211_in_dense_14239 = glam_release!(__active_14211_in_dense_14239, glam_args)
                                    _active_14211 = glam_release!(_active_14211, glam_args)
                                    _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                                    __active_14211_nnz_14242 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_14211_use_dense_14240 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_14211_to_sparse_14241 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_to_sparse_14241, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_cb49e0b459a0471e89ab56ed90aeae53(_D_bucket_prev_14177, _D_bucket_14176, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, __active_14211_nnz_14242, __active_14211_use_dense_14240, __active_14211_to_sparse_14241, finch_size(_D_bucket_prev_14177, 0), finch_size(_active_14211, 0))
                                    __active_14211_nnz_14242 = glam_release!(__active_14211_nnz_14242, glam_args)
                                    if __active_14211_to_sparse_14241[]
                                        __active_14211_to_sparse_14241 = glam_release!(__active_14211_to_sparse_14241, glam_args)
                                        __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                                        __active_14211_alt_14237 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14211, 0), ))
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_aa36755d2c9e4261857c632d029ea61f(_active_14211, __D_bucket_14176_prev_14212, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_alt_14237, finch_size(_active_14211, 0))
                                    else
                                        __active_14211_to_sparse_14241 = glam_release!(__active_14211_to_sparse_14241, glam_args)
                                    end
                                else
                                    __active_14211_in_dense_14239 = glam_release!(__active_14211_in_dense_14239, glam_args)
                                    __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                                    __active_14211_alt_14237 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_ecff1708ddb74c84bff68c8b10c8e63f(_D_bucket_prev_14177, _D_bucket_14176, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_alt_14237, finch_size(_D_bucket_prev_14177, 0))
                                    __active_14211_stored_14243 = glam_dimension_size(__active_14211_alt_14237, 0)
                                    __active_14211_use_dense_14240 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_2923c50529b945f3a755e7c34f630440(__active_14211_stored_14243, __active_14211_alt_14237, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_use_dense_14240)
                                    __active_14211_stored_14243 = glam_release!(__active_14211_stored_14243, glam_args)
                                    if __active_14211_use_dense_14240[]
                                        _active_14211 = glam_release!(_active_14211, glam_args)
                                        _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14211_alt_14237, 0), ))
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_4b911339baf14ae0aa6a4946d81ad497(__active_14211_alt_14237, __D_bucket_14176_prev_14212, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, finch_size(__active_14211_alt_14237, 0))
                                    end
                                end
                                __active_14211_in_dense_14239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_ebb69801b81c4608b9205da837c93de6(__active_14211_use_dense_14240, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_dense_14239)
                                if __active_14211_use_dense_14240[]
                                    __active_14211_use_dense_14240 = glam_release!(__active_14211_use_dense_14240, glam_args)
                                    _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14180, 1), ))
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_prev_14177, _D_reached_14201, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_7196cfd5694742b49e6aafe71278d19f(_active_14211, _D_bucket_14176, _D_bucket_prev_14177, _G_L_14180, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_reached_14201, finch_size(_active_14211, 0), finch_size(_G_L_14180, 1))
                                    _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                                else
                                    __active_14211_use_dense_14240 = glam_release!(__active_14211_use_dense_14240, glam_args)
                                    _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14180, 1), ))
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_prev_14177, _D_reached_14201, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_6793d47e84bb43d69082d36962939572(__active_14211_alt_14237, _D_bucket_14176, _D_bucket_prev_14177, _G_L_14180, __D_bucket_14176_prev_14212, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_reached_14201, finch_size(__active_14211_alt_14237, 0), finch_size(_G_L_14180, 1))
                                    _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                                end
                                _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_f69c26af8db34ec59e8f1f228c198c01(D, _D_reached_14201, _lo_14199, _hi_14200, _D_bucket_prev_14177, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _start_14175, _D_bucket_14176, _count_14198, _condition_14205, finch_size(D, 0), finch_size(_D_reached_14201, 0), finch_size(_D_bucket_14176, 0))
                                _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                                _count_14198 = glam_release!(_count_14198, glam_args)
                            end
                            _condition_14205 = glam_release!(_condition_14205, glam_args)
                            break
                        end
                        _condition_14205 = glam_release!(_condition_14205, glam_args)
                        __active_14211_in_alt_14244 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_alt_14244, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_4b615b4bb0bd4e6c978eb1dcc92d349c(__active_14211_in_dense_14239, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_alt_14244)
                        __active_14211_in_dense_14239 = glam_release!(__active_14211_in_dense_14239, glam_args)
                        _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                        _D_bucket_prev_14177 = glam_release!(_D_bucket_prev_14177, glam_args)
                        if __active_14211_in_alt_14244[]
                            __active_14211_in_alt_14244 = glam_release!(__active_14211_in_alt_14244, glam_args)
                            _active_14211 = glam_release!(_active_14211, glam_args)
                            _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14211_alt_14237, 0), ))
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_87c4d27c5aca4b8786e0ea21abbe97c7(__active_14211_alt_14237, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, finch_size(__active_14211_alt_14237, 0))
                            __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                        else
                            __active_14211_in_alt_14244 = glam_release!(__active_14211_in_alt_14244, glam_args)
                            __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                        end
                        break
                    end
                    _condition_14205 = glam_release!(_condition_14205, glam_args)
                    _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                    _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_14213 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_14203 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_14197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_14206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14206, _delta_14174, _start_14175, D, ) = kernel_5aadf17adab64fcd8f6181dd6561ce6d(D, _lo_14199, _hi_14200, __D_bucket_14176_prev_14212, _G_H_14183, _bucket_14196, _start_14175, _delta_14174, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_L_14180, _active_14211, _D_bucket_14176, _active_14213, _D_reached_heavy_14203, _remaining_14197, _condition_14206, finch_size(D, 0), finch_size(__D_bucket_14176_prev_14212, 0), finch_size(_G_H_14183, 1), finch_size(_active_14213, 0), finch_size(_D_reached_heavy_14203, 0))
                    _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                    _D_reached_heavy_14203 = glam_release!(_D_reached_heavy_14203, glam_args)
                    _hi_14200 = glam_release!(_hi_14200, glam_args)
                    _lo_14199 = glam_release!(_lo_14199, glam_args)
                    _remaining_14197 = glam_release!(_remaining_14197, glam_args)
                    while _condition_14206[]
                        _condition_14206 = glam_release!(_condition_14206, glam_args)
                        _lo_14199 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_14200 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_afd036fe044f414bbfd9151118d186ec(_start_14175, _bucket_14196, _delta_14174, D, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _lo_14199, _hi_14200, _D_bucket_14176, _count_14198, _condition_14205, finch_size(D, 0), finch_size(_D_bucket_14176, 0))
                        _count_14198 = glam_release!(_count_14198, glam_args)
                        while _condition_14205[]
                            _condition_14205 = glam_release!(_condition_14205, glam_args)
                            _D_bucket_prev_14177 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_14176, 0), ))
                            _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_14176, 0), ))
                            _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_14238 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_14177, _D_bucket_14176 = _D_bucket_14176, _D_bucket_prev_14177
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _init_arg_14238, _lo_14199, _start_14175, D, ) = kernel_5b97082486884bc7a6f77a80cd780b55(_D_bucket_14176, _G_L_14180, D, _lo_14199, _hi_14200, _active_14211, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _active_14213, _bucket_14196, _delta_14174, _start_14175, _D_bucket_prev_14177, _D_reached_14201, _count_14198, _condition_14205, _init_arg_14238, finch_size(_D_bucket_14176, 0), finch_size(_G_L_14180, 1), finch_size(D, 0), finch_size(_D_bucket_prev_14177, 0), finch_size(_D_reached_14201, 0))
                            _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                            _count_14198 = glam_release!(_count_14198, glam_args)
                            __active_14211_alt_14237 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14238[]))), Int(_init_arg_14238[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14238[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_14238 = glam_release!(_init_arg_14238, glam_args)
                            __active_14211_in_dense_14239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_df21d9a3d0b144efbb6bb46118ff88a4(__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_dense_14239)
                            while _condition_14205[]
                                _condition_14205 = glam_release!(_condition_14205, glam_args)
                                _active_14211 = glam_release!(_active_14211, glam_args)
                                _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                                _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                                _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_3556ce1a486048ac9e00d8e2113bc350(_D_bucket_prev_14177, _D_bucket_14176, _G_L_14180, D, _lo_14199, _hi_14200, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _active_14213, _bucket_14196, _delta_14174, _start_14175, _active_14211, _D_reached_14201, _count_14198, _condition_14205, finch_size(_D_bucket_prev_14177, 0), finch_size(_D_bucket_14176, 0), finch_size(_G_L_14180, 1), finch_size(D, 0), finch_size(_active_14211, 0), finch_size(_D_reached_14201, 0))
                                _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                                _count_14198 = glam_release!(_count_14198, glam_args)
                                while _condition_14205[]
                                    _condition_14205 = glam_release!(_condition_14205, glam_args)
                                    if __active_14211_in_dense_14239[]
                                        __active_14211_in_dense_14239 = glam_release!(__active_14211_in_dense_14239, glam_args)
                                        _active_14211 = glam_release!(_active_14211, glam_args)
                                        _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_14177, 0), ))
                                        __active_14211_nnz_14242 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_14211_use_dense_14240 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_14211_to_sparse_14241 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_to_sparse_14241, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_cac257c8838440e4b5205ae4a4999771(_D_bucket_prev_14177, _D_bucket_14176, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, __active_14211_nnz_14242, __active_14211_use_dense_14240, __active_14211_to_sparse_14241, finch_size(_D_bucket_prev_14177, 0), finch_size(_active_14211, 0))
                                        __active_14211_nnz_14242 = glam_release!(__active_14211_nnz_14242, glam_args)
                                        if __active_14211_to_sparse_14241[]
                                            __active_14211_to_sparse_14241 = glam_release!(__active_14211_to_sparse_14241, glam_args)
                                            __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                                            __active_14211_alt_14237 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14211, 0), ))
                                            (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_f4e11aed4dc24b7e92363eea8463eb98(_active_14211, __D_bucket_14176_prev_14212, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_alt_14237, finch_size(_active_14211, 0))
                                        else
                                            __active_14211_to_sparse_14241 = glam_release!(__active_14211_to_sparse_14241, glam_args)
                                        end
                                    else
                                        __active_14211_in_dense_14239 = glam_release!(__active_14211_in_dense_14239, glam_args)
                                        __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                                        __active_14211_alt_14237 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_14177, 0), ))
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_d3893ab27cfd46b3b4ff12cf11428e52(_D_bucket_prev_14177, _D_bucket_14176, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_alt_14237, finch_size(_D_bucket_prev_14177, 0))
                                        __active_14211_stored_14243 = glam_dimension_size(__active_14211_alt_14237, 0)
                                        __active_14211_use_dense_14240 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_44b70da7afb546a28c70aa5e6a460a73(__active_14211_stored_14243, __active_14211_alt_14237, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_use_dense_14240)
                                        __active_14211_stored_14243 = glam_release!(__active_14211_stored_14243, glam_args)
                                        if __active_14211_use_dense_14240[]
                                            _active_14211 = glam_release!(_active_14211, glam_args)
                                            _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14211_alt_14237, 0), ))
                                            (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_238514223c0b406382f56eed33af3a7f(__active_14211_alt_14237, __D_bucket_14176_prev_14212, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, finch_size(__active_14211_alt_14237, 0))
                                        end
                                    end
                                    __active_14211_in_dense_14239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14211_use_dense_14240, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_75a8b99fa5e940c4927fc51ee98d5507(__active_14211_use_dense_14240, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_dense_14239)
                                    if __active_14211_use_dense_14240[]
                                        __active_14211_use_dense_14240 = glam_release!(__active_14211_use_dense_14240, glam_args)
                                        _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14180, 1), ))
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_prev_14177, _D_reached_14201, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_2fd58142b3854a849ffd1839ed5ac4e5(_active_14211, _D_bucket_14176, _D_bucket_prev_14177, _G_L_14180, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_reached_14201, finch_size(_active_14211, 0), finch_size(_G_L_14180, 1))
                                        _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                                    else
                                        __active_14211_use_dense_14240 = glam_release!(__active_14211_use_dense_14240, glam_args)
                                        _D_reached_14201 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_14180, 1), ))
                                        (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_prev_14177, _D_reached_14201, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_b8c6de2411a449f2989379bf290db4b1(__active_14211_alt_14237, _D_bucket_14176, _D_bucket_prev_14177, _G_L_14180, __D_bucket_14176_prev_14212, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _D_reached_14201, finch_size(__active_14211_alt_14237, 0), finch_size(_G_L_14180, 1))
                                        _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                                    end
                                    _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_14198 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_14205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _D_bucket_prev_14177, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14205, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_01248b694db345d59c7c4d7cdcdab10c(D, _D_reached_14201, _lo_14199, _hi_14200, _D_bucket_prev_14177, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_dense_14239, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, _D_bucket_14176, _count_14198, _condition_14205, finch_size(D, 0), finch_size(_D_reached_14201, 0), finch_size(_D_bucket_14176, 0))
                                    _D_reached_14201 = glam_release!(_D_reached_14201, glam_args)
                                    _count_14198 = glam_release!(_count_14198, glam_args)
                                end
                                _condition_14205 = glam_release!(_condition_14205, glam_args)
                                break
                            end
                            _condition_14205 = glam_release!(_condition_14205, glam_args)
                            __active_14211_in_alt_14244 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14211_in_alt_14244, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_a587b5b0680e48989977a78dcbc8fbc3(__active_14211_in_dense_14239, __D_bucket_14176_prev_14212, __active_14211_alt_14237, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, __active_14211_in_alt_14244)
                            __active_14211_in_dense_14239 = glam_release!(__active_14211_in_dense_14239, glam_args)
                            _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                            _D_bucket_prev_14177 = glam_release!(_D_bucket_prev_14177, glam_args)
                            if __active_14211_in_alt_14244[]
                                __active_14211_in_alt_14244 = glam_release!(__active_14211_in_alt_14244, glam_args)
                                _active_14211 = glam_release!(_active_14211, glam_args)
                                _active_14211 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14211_alt_14237, 0), ))
                                (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, ) = kernel_e6f07d06af6d489aa199b5e9be616167(__active_14211_alt_14237, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14213, _bucket_14196, _delta_14174, _hi_14200, _lo_14199, _start_14175, D, _active_14211, finch_size(__active_14211_alt_14237, 0))
                                __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                            else
                                __active_14211_in_alt_14244 = glam_release!(__active_14211_in_alt_14244, glam_args)
                                __active_14211_alt_14237 = glam_release!(__active_14211_alt_14237, glam_args)
                            end
                            break
                        end
                        _condition_14205 = glam_release!(_condition_14205, glam_args)
                        _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                        _D_bucket_14176 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_a6863d1900574ab4be65df800d3a9b0a(D, _lo_14199, _hi_14200, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, _D_bucket_14176, finch_size(D, 0))
                        _hi_14200 = glam_release!(_hi_14200, glam_args)
                        _lo_14199 = glam_release!(_lo_14199, glam_args)
                        if __active_14213_in_dense_14247[]
                            __active_14213_in_dense_14247 = glam_release!(__active_14213_in_dense_14247, glam_args)
                            _active_14213 = glam_release!(_active_14213, glam_args)
                            _active_14213 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_14176_prev_14212, 0), ))
                            __active_14213_nnz_14250 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_14213_use_dense_14248 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_14213_to_sparse_14249 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_to_sparse_14249, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_54ad28f0cd35438d99b5a40006ed0fb3(__D_bucket_14176_prev_14212, _D_bucket_14176, __active_14213_alt_14245, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _start_14175, D, _active_14213, __active_14213_nnz_14250, __active_14213_use_dense_14248, __active_14213_to_sparse_14249, finch_size(__D_bucket_14176_prev_14212, 0), finch_size(_active_14213, 0))
                            __active_14213_nnz_14250 = glam_release!(__active_14213_nnz_14250, glam_args)
                            if __active_14213_to_sparse_14249[]
                                __active_14213_to_sparse_14249 = glam_release!(__active_14213_to_sparse_14249, glam_args)
                                __active_14213_alt_14245 = glam_release!(__active_14213_alt_14245, glam_args)
                                __active_14213_alt_14245 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14213, 0), ))
                                (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_f13b536dbfa94c7b912dab1456d8f8bc(_active_14213, __D_bucket_14176_prev_14212, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _start_14175, D, __active_14213_alt_14245, finch_size(_active_14213, 0))
                            else
                                __active_14213_to_sparse_14249 = glam_release!(__active_14213_to_sparse_14249, glam_args)
                            end
                        else
                            __active_14213_in_dense_14247 = glam_release!(__active_14213_in_dense_14247, glam_args)
                            __active_14213_alt_14245 = glam_release!(__active_14213_alt_14245, glam_args)
                            __active_14213_alt_14245 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_14176_prev_14212, 0), ))
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_10e01a27e758472d971abd43e1e08689(__D_bucket_14176_prev_14212, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, __active_14213_alt_14245, finch_size(__D_bucket_14176_prev_14212, 0))
                            __active_14213_stored_14251 = glam_dimension_size(__active_14213_alt_14245, 0)
                            __active_14213_use_dense_14248 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_7b676ffaac2d4a4fa55e7d976d335081(__active_14213_stored_14251, __active_14213_alt_14245, __D_bucket_14176_prev_14212, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, __active_14213_use_dense_14248)
                            __active_14213_stored_14251 = glam_release!(__active_14213_stored_14251, glam_args)
                            if __active_14213_use_dense_14248[]
                                _active_14213 = glam_release!(_active_14213, glam_args)
                                _active_14213 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14213_alt_14245, 0), ))
                                (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_0723969223e54560a5ad1b03eb8626cb(__active_14213_alt_14245, __D_bucket_14176_prev_14212, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _start_14175, D, _active_14213, finch_size(__active_14213_alt_14245, 0))
                            end
                        end
                        __active_14213_in_dense_14247 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, __active_14213_use_dense_14248, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_14a7af71fe7046839a4c89c2d1681036(__active_14213_use_dense_14248, __D_bucket_14176_prev_14212, __active_14213_alt_14245, _D_bucket_14176, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, __active_14213_in_dense_14247)
                        if __active_14213_use_dense_14248[]
                            __active_14213_use_dense_14248 = glam_release!(__active_14213_use_dense_14248, glam_args)
                            _D_reached_heavy_14203 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_14183, 1), ))
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_reached_heavy_14203, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_ed07a02a5aa34d7fb5f75ec0e1fdc508(_active_14213, _D_bucket_14176, __D_bucket_14176_prev_14212, _G_H_14183, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_L_14180, _active_14211, _bucket_14196, _delta_14174, _start_14175, D, _D_reached_heavy_14203, finch_size(_active_14213, 0), finch_size(_G_H_14183, 1))
                            _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                        else
                            __active_14213_use_dense_14248 = glam_release!(__active_14213_use_dense_14248, glam_args)
                            _D_reached_heavy_14203 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_14183, 1), ))
                            (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _D_reached_heavy_14203, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, ) = kernel_c56e7a4938a4430faae20c240f106e1a(__active_14213_alt_14245, _D_bucket_14176, __D_bucket_14176_prev_14212, _G_H_14183, __active_14213_in_dense_14247, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _delta_14174, _start_14175, D, _D_reached_heavy_14203, finch_size(__active_14213_alt_14245, 0), finch_size(_G_H_14183, 1))
                            _D_bucket_14176 = glam_release!(_D_bucket_14176, glam_args)
                        end
                        _remaining_14197 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_14206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _bucket_14196, _condition_14206, _delta_14174, _start_14175, D, ) = kernel_0bc9ec009fdd44889b13fbdb0daf592d(D, _D_reached_heavy_14203, _bucket_14196, _start_14175, _delta_14174, __D_bucket_14176_prev_14212, __active_14213_alt_14245, __active_14213_in_dense_14247, _G_H_14183, _G_L_14180, _active_14211, _active_14213, _remaining_14197, _condition_14206, finch_size(D, 0), finch_size(_D_reached_heavy_14203, 0))
                        _D_reached_heavy_14203 = glam_release!(_D_reached_heavy_14203, glam_args)
                        _remaining_14197 = glam_release!(_remaining_14197, glam_args)
                    end
                    _condition_14206 = glam_release!(_condition_14206, glam_args)
                    break
                end
                _condition_14206 = glam_release!(_condition_14206, glam_args)
                __active_14213_in_alt_14252 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_14213_in_alt_14252, D, ) = kernel_e38d8124b382449db4ca825ba58702e1(__active_14213_in_dense_14247, D, __active_14213_in_alt_14252)
                __D_bucket_14176_prev_14212 = glam_release!(__D_bucket_14176_prev_14212, glam_args)
                __active_14213_alt_14245 = glam_release!(__active_14213_alt_14245, glam_args)
                __active_14213_in_dense_14247 = glam_release!(__active_14213_in_dense_14247, glam_args)
                _G_H_14183 = glam_release!(_G_H_14183, glam_args)
                _G_L_14180 = glam_release!(_G_L_14180, glam_args)
                _active_14211 = glam_release!(_active_14211, glam_args)
                _active_14213 = glam_release!(_active_14213, glam_args)
                _bucket_14196 = glam_release!(_bucket_14196, glam_args)
                _delta_14174 = glam_release!(_delta_14174, glam_args)
                _start_14175 = glam_release!(_start_14175, glam_args)
                if __active_14213_in_alt_14252[]
                    __active_14213_in_alt_14252 = glam_release!(__active_14213_in_alt_14252, glam_args)
                else
                    __active_14213_in_alt_14252 = glam_release!(__active_14213_in_alt_14252, glam_args)
                end
                break
            end
            _condition_14206 = glam_release!(_condition_14206, glam_args)
            _G_H_14183 = glam_release!(_G_H_14183, glam_args)
            _G_L_14180 = glam_release!(_G_L_14180, glam_args)
            _bucket_14196 = glam_release!(_bucket_14196, glam_args)
            _delta_14174 = glam_release!(_delta_14174, glam_args)
            _start_14175 = glam_release!(_start_14175, glam_args)
        end
    else
        _condition_14209 = glam_release!(_condition_14209, glam_args)
        _changed_14275 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_14275, D, G, ) = kernel_f7fb32b9d9fb45c8bddf1ffe0b6a9936(D, G, _changed_14275)
        while _changed_14275[]
            _changed_14275 = glam_release!(_changed_14275, glam_args)
            _D_prev_14214 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_14220 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_14214, _init_arg_14220, D, G, ) = kernel_badf157ca1354a58a1e0bc02b2864ab4(D, G, _D_prev_14214, _init_arg_14220, finch_size(D, 0))
            _active_14215 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14220[]))), Int(_init_arg_14220[])))
            _init_arg_14220 = glam_release!(_init_arg_14220, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_14254 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_14214, _init_arg_14254, D, G, ) = kernel_119b160454b14e778e7ac99e464b38a3(D, G, _active_14215, _D_prev_14214, D_new, _init_arg_14254, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_14215 = glam_release!(_active_14215, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_14215_alt_14253 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14254[]))), Int(_init_arg_14254[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14254[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14254 = glam_release!(_init_arg_14254, glam_args)
            __active_14215_in_dense_14255 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_14268 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_14215_alt_14253, __active_14215_in_dense_14255, _D_prev_14214, _changed_14268, D, G, ) = kernel_0e483cd61bd5444ba4c94dd5c114071c(__active_14215_alt_14253, _D_prev_14214, D, G, __active_14215_in_dense_14255, _changed_14268)
            while _changed_14268[]
                _changed_14268 = glam_release!(_changed_14268, glam_args)
                _active_14215 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_14214, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_14214, 0), ))
                _changed_14261 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_14215_alt_14253, __active_14215_in_dense_14255, _D_prev_14214, _active_14215, _changed_14261, D, G, ) = kernel_db48d7397ca64976b43a573c975fde06(_D_prev_14214, D, G, __active_14215_alt_14253, __active_14215_in_dense_14255, _active_14215, D_new, _changed_14261, finch_size(_D_prev_14214, 0), finch_size(G, 1), finch_size(_active_14215, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                while _changed_14261[]
                    _changed_14261 = glam_release!(_changed_14261, glam_args)
                    __D_prev_14214_prev_14262 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_14214, 0), ))
                    (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_in_dense_14255, _D_prev_14214, _active_14215, D, G, ) = kernel_f3f68e502eae4098873a88c6407caac9(_D_prev_14214, __active_14215_alt_14253, __active_14215_in_dense_14255, _active_14215, D, G, __D_prev_14214_prev_14262, finch_size(_D_prev_14214, 0))
                    if __active_14215_in_dense_14255[]
                        __active_14215_in_dense_14255 = glam_release!(__active_14215_in_dense_14255, glam_args)
                        _active_14215 = glam_release!(_active_14215, glam_args)
                        _active_14215 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_14214, 0), ))
                        __active_14215_nnz_14258 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_14215_use_dense_14256 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_14215_to_sparse_14257 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_to_sparse_14257, __active_14215_use_dense_14256, _D_prev_14214, _active_14215, D, G, ) = kernel_fde0fc3a363d4747b9a7c453cee08138(_D_prev_14214, D, __D_prev_14214_prev_14262, __active_14215_alt_14253, G, _active_14215, __active_14215_nnz_14258, __active_14215_use_dense_14256, __active_14215_to_sparse_14257, finch_size(_D_prev_14214, 0), finch_size(_active_14215, 0))
                        __active_14215_nnz_14258 = glam_release!(__active_14215_nnz_14258, glam_args)
                        if __active_14215_to_sparse_14257[]
                            __active_14215_to_sparse_14257 = glam_release!(__active_14215_to_sparse_14257, glam_args)
                            __active_14215_alt_14253 = glam_release!(__active_14215_alt_14253, glam_args)
                            __active_14215_alt_14253 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_14215, 0), ))
                            (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_use_dense_14256, _D_prev_14214, _active_14215, D, G, ) = kernel_aa4554c05f81468f93775faac33a2619(_active_14215, __D_prev_14214_prev_14262, __active_14215_use_dense_14256, _D_prev_14214, D, G, __active_14215_alt_14253, finch_size(_active_14215, 0))
                        else
                            __active_14215_to_sparse_14257 = glam_release!(__active_14215_to_sparse_14257, glam_args)
                        end
                    else
                        __active_14215_in_dense_14255 = glam_release!(__active_14215_in_dense_14255, glam_args)
                        __active_14215_alt_14253 = glam_release!(__active_14215_alt_14253, glam_args)
                        __active_14215_alt_14253 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_14214, 0), ))
                        (__D_prev_14214_prev_14262, __active_14215_alt_14253, _D_prev_14214, _active_14215, D, G, ) = kernel_dbabda2038c84d0296e00cc65fd5ba05(_D_prev_14214, D, __D_prev_14214_prev_14262, _active_14215, G, __active_14215_alt_14253, finch_size(_D_prev_14214, 0))
                        __active_14215_stored_14259 = glam_dimension_size(__active_14215_alt_14253, 0)
                        __active_14215_use_dense_14256 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_use_dense_14256, _D_prev_14214, _active_14215, D, G, ) = kernel_5f662ac7e3f84240b183fb66a66fdf2e(__active_14215_stored_14259, __active_14215_alt_14253, __D_prev_14214_prev_14262, _D_prev_14214, _active_14215, D, G, __active_14215_use_dense_14256)
                        __active_14215_stored_14259 = glam_release!(__active_14215_stored_14259, glam_args)
                        if __active_14215_use_dense_14256[]
                            _active_14215 = glam_release!(_active_14215, glam_args)
                            _active_14215 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_14215_alt_14253, 0), ))
                            (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_use_dense_14256, _D_prev_14214, _active_14215, D, G, ) = kernel_b1333f1d048741b6a3134af8b6cd299a(__active_14215_alt_14253, __D_prev_14214_prev_14262, __active_14215_use_dense_14256, _D_prev_14214, D, G, _active_14215, finch_size(__active_14215_alt_14253, 0))
                        end
                    end
                    __active_14215_in_dense_14255 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_in_dense_14255, __active_14215_use_dense_14256, _D_prev_14214, _active_14215, D, G, ) = kernel_cc91873018224327986fb25cd698bb96(__active_14215_use_dense_14256, __D_prev_14214_prev_14262, __active_14215_alt_14253, _D_prev_14214, _active_14215, D, G, __active_14215_in_dense_14255)
                    if __active_14215_use_dense_14256[]
                        __active_14215_use_dense_14256 = glam_release!(__active_14215_use_dense_14256, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_in_dense_14255, _D_prev_14214, _active_14215, D, D_new, G, ) = kernel_28ea62583cc346bcaff15c7f349b6aa0(_active_14215, D, _D_prev_14214, G, __D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_in_dense_14255, D_new, finch_size(_active_14215, 0), finch_size(G, 1))
                    else
                        __active_14215_use_dense_14256 = glam_release!(__active_14215_use_dense_14256, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_in_dense_14255, _D_prev_14214, _active_14215, D, D_new, G, ) = kernel_df5afe2b5eb14da589346a7511bd390f(__active_14215_alt_14253, D, _D_prev_14214, G, __D_prev_14214_prev_14262, __active_14215_in_dense_14255, _active_14215, D_new, finch_size(__active_14215_alt_14253, 0), finch_size(G, 1))
                    end
                    __D_prev_14214_changed_14264 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_14267 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_14261 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_14215_alt_14253, __active_14215_in_dense_14255, _D_prev_14214, _active_14215, _changed_14261, D, G, ) = kernel_3b34bfb72fe24dfcb89ce273fc9a2166(D, D_new, _D_prev_14214, __D_prev_14214_prev_14262, __active_14215_alt_14253, __active_14215_in_dense_14255, _active_14215, G, __D_prev_14214_changed_14264, _D_changed_14267, _changed_14261, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_14214, 0))
                    __D_prev_14214_changed_14264 = glam_release!(__D_prev_14214_changed_14264, glam_args)
                    __D_prev_14214_prev_14262 = glam_release!(__D_prev_14214_prev_14262, glam_args)
                    _D_changed_14267 = glam_release!(_D_changed_14267, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_14261 = glam_release!(_changed_14261, glam_args)
                break
            end
            _changed_14268 = glam_release!(_changed_14268, glam_args)
            __active_14215_in_alt_14260 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_14215_in_alt_14260, D, ) = kernel_e38d8124b382449db4ca825ba58702e1(__active_14215_in_dense_14255, D, __active_14215_in_alt_14260)
            __active_14215_alt_14253 = glam_release!(__active_14215_alt_14253, glam_args)
            __active_14215_in_dense_14255 = glam_release!(__active_14215_in_dense_14255, glam_args)
            _D_prev_14214 = glam_release!(_D_prev_14214, glam_args)
            _active_14215 = glam_release!(_active_14215, glam_args)
            if __active_14215_in_alt_14260[]
                __active_14215_in_alt_14260 = glam_release!(__active_14215_in_alt_14260, glam_args)
            else
                __active_14215_in_alt_14260 = glam_release!(__active_14215_in_alt_14260, glam_args)
            end
            break
        end
        _changed_14275 = glam_release!(_changed_14275, glam_args)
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
