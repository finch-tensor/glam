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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#15432 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_e3cc8f4f4e184f91a708a393b00fc870(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        for v10 = 1:v4
            for v11 = 1:v5
                v2[v11,v10] <<Finch.initwrite(Inf)>>= ifelse(v0[v11,v10],0.0,Inf)
            end
        end
        v3[] := true
        return v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#15403 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15404 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15401, #init_arg#15403, #init_arg#15404, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_f7880d84319b490099a08088cfb38397(v0,v1,v2,v3,v4,v5,v6)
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

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#15406 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15407 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15401, #init_arg#15406, #init_arg#15407, D, G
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
    Finch.@finch_kernel function kernel_c1891b46c5c94054814c829392f27ff1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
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

# block kernel 3
# arguments: ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15402_alt#15405, ##active#15402_in_dense#15408, #D_prev#15401, #changed#15423, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9e67e61fd8654b4aacc6bbe27c113389(v0,v1,v2,v3,v4,v5)
        v4[] := true
        v5[] := true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 4
# arguments: #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#15414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15402_alt#15405, ##active#15402_in_dense#15408, #D_prev#15401, #active#15402, #changed#15414, D, G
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
    Finch.@finch_kernel function kernel_5825f9fddb2747aa9f7662a9273f235c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v16,v17,v18,v19)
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

# block kernel 5
# arguments: #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_in_dense#15408, #D_prev#15401, #active#15402, D, G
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
    Finch.@finch_kernel function kernel_cb8c78a9fca94508aa9ccd43ef3254a5(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 6
# arguments: #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_nnz#15411 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15402_use_dense#15409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15402_to_sparse#15410 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_to_sparse#15410, ##active#15402_use_dense#15409, #D_prev#15401, #active#15402, D, G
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
    Finch.@finch_kernel function kernel_3f34ba583b6745ed80cdffa0507143f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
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

# block kernel 7
# arguments: #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_use_dense#15409 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_use_dense#15409, #D_prev#15401, #active#15402, D, G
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
    Finch.@finch_kernel function kernel_ded437df38f04b9d86f734276a65645c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

# block kernel 8
# arguments: #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, #D_prev#15401, #active#15402, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_2c5fa9c44dd04f8687683523a4b3a79e(v0,v1,v2,v3,v4,v5,v6,v7)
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

# block kernel 9
# arguments: ##active#15402_stored#15412 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_use_dense#15409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_use_dense#15409, #D_prev#15401, #active#15402, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7ffdeacc900a42c4bda90c82ae1b1512(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 10
# arguments: ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_use_dense#15409 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_use_dense#15409, #D_prev#15401, #active#15402, D, G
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
    Finch.@finch_kernel function kernel_9ae775b938c7404d9b5f107e90b1ae1f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 11
# arguments: ##active#15402_use_dense#15409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_in_dense#15408, ##active#15402_use_dense#15409, #D_prev#15401, #active#15402, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fcbe9cb772f5499abc88953af8649578(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 12
# arguments: #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_in_dense#15408, #D_prev#15401, #active#15402, D, D_new, G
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
    Finch.@finch_kernel function kernel_4422c21978314d568661f2e84af89535(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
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

# block kernel 13
# arguments: ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15401_prev#15415, ##active#15402_alt#15405, ##active#15402_in_dense#15408, #D_prev#15401, #active#15402, D, D_new, G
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
    Finch.@finch_kernel function kernel_29f55ccb072645cc8ff852bad83c9f66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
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

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15401 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_prev#15415 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_alt#15405 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15401_changed#15418 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15422 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15402_alt#15405, ##active#15402_in_dense#15408, #D_prev#15401, #active#15402, #changed#15414, D, G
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
    Finch.@finch_kernel function kernel_df3cedd316704806adfcd3bef1a8e230(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 15
# arguments: ##active#15402_in_dense#15408 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15402_in_alt#15413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15402_in_alt#15413, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7b260b6f07904d9ab9f262c700b0c59f(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))

function multi_source_sssp(G, S)
    local D, _changed_15432, _D_prev_15401, _init_arg_15403, _init_arg_15404, _active_15402, D_new, _init_arg_15406, _init_arg_15407, __active_15402_alt_15405, __active_15402_in_dense_15408, _changed_15423, _changed_15414, __D_prev_15401_prev_15415, __active_15402_nnz_15411, __active_15402_use_dense_15409, __active_15402_to_sparse_15410, __active_15402_stored_15412, __D_prev_15401_changed_15418, _D_changed_15422, __active_15402_in_alt_15413
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_15432 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_15432, D, G, ) = kernel_e3cc8f4f4e184f91a708a393b00fc870(S, G, D, _changed_15432, finch_size(S, 0), finch_size(S, 1))
    while _changed_15432[]
        _changed_15432 = glam_release!(_changed_15432, glam_args)
        _D_prev_15401 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_15403 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_15404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_15401, _init_arg_15403, _init_arg_15404, D, G, ) = kernel_f7880d84319b490099a08088cfb38397(D, G, _D_prev_15401, _init_arg_15403, _init_arg_15404, finch_size(D, 0), finch_size(D, 1))
        _active_15402 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15403[]) * Int(_init_arg_15404[]))), Int(_init_arg_15404[])), Int(_init_arg_15403[])))
        _init_arg_15403 = glam_release!(_init_arg_15403, glam_args)
        _init_arg_15404 = glam_release!(_init_arg_15404, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_15406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_15407 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_15401, _init_arg_15406, _init_arg_15407, D, G, ) = kernel_c1891b46c5c94054814c829392f27ff1(D, G, _active_15402, _D_prev_15401, D_new, _init_arg_15406, _init_arg_15407, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _active_15402 = glam_release!(_active_15402, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_15402_alt_15405 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15406[]) * Int(_init_arg_15407[]))), Int(_init_arg_15407[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_15406[]) + 1)), zeros(Bool, Int(_init_arg_15406[]) * Int(_init_arg_15407[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_15406[])))
        _init_arg_15406 = glam_release!(_init_arg_15406, glam_args)
        _init_arg_15407 = glam_release!(_init_arg_15407, glam_args)
        __active_15402_in_dense_15408 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_15423 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15402_alt_15405, __active_15402_in_dense_15408, _D_prev_15401, _changed_15423, D, G, ) = kernel_9e67e61fd8654b4aacc6bbe27c113389(__active_15402_alt_15405, _D_prev_15401, D, G, __active_15402_in_dense_15408, _changed_15423)
        while _changed_15423[]
            _changed_15423 = glam_release!(_changed_15423, glam_args)
            _active_15402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), ))
            _changed_15414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_15402_alt_15405, __active_15402_in_dense_15408, _D_prev_15401, _active_15402, _changed_15414, D, G, ) = kernel_5825f9fddb2747aa9f7662a9273f235c(_D_prev_15401, D, G, __active_15402_alt_15405, __active_15402_in_dense_15408, _active_15402, D_new, _changed_15414, finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), finch_size(G, 1), finch_size(_active_15402, 0), finch_size(_active_15402, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            while _changed_15414[]
                _changed_15414 = glam_release!(_changed_15414, glam_args)
                __D_prev_15401_prev_15415 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), ))
                (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_in_dense_15408, _D_prev_15401, _active_15402, D, G, ) = kernel_cb8c78a9fca94508aa9ccd43ef3254a5(_D_prev_15401, __active_15402_alt_15405, __active_15402_in_dense_15408, _active_15402, D, G, __D_prev_15401_prev_15415, finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1))
                if __active_15402_in_dense_15408[]
                    __active_15402_in_dense_15408 = glam_release!(__active_15402_in_dense_15408, glam_args)
                    _active_15402 = glam_release!(_active_15402, glam_args)
                    _active_15402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), ))
                    __active_15402_nnz_15411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_15402_use_dense_15409 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_15402_to_sparse_15410 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_to_sparse_15410, __active_15402_use_dense_15409, _D_prev_15401, _active_15402, D, G, ) = kernel_3f34ba583b6745ed80cdffa0507143f4(_D_prev_15401, D, __D_prev_15401_prev_15415, __active_15402_alt_15405, G, _active_15402, __active_15402_nnz_15411, __active_15402_use_dense_15409, __active_15402_to_sparse_15410, finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), finch_size(_active_15402, 0), finch_size(_active_15402, 1))
                    __active_15402_nnz_15411 = glam_release!(__active_15402_nnz_15411, glam_args)
                    if __active_15402_to_sparse_15410[]
                        __active_15402_to_sparse_15410 = glam_release!(__active_15402_to_sparse_15410, glam_args)
                        __active_15402_alt_15405 = glam_release!(__active_15402_alt_15405, glam_args)
                        __active_15402_alt_15405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_15402, 0), finch_size(_active_15402, 1), ))
                        (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_use_dense_15409, _D_prev_15401, _active_15402, D, G, ) = kernel_ded437df38f04b9d86f734276a65645c(_active_15402, __D_prev_15401_prev_15415, __active_15402_use_dense_15409, _D_prev_15401, D, G, __active_15402_alt_15405, finch_size(_active_15402, 0), finch_size(_active_15402, 1))
                    else
                        __active_15402_to_sparse_15410 = glam_release!(__active_15402_to_sparse_15410, glam_args)
                    end
                else
                    __active_15402_in_dense_15408 = glam_release!(__active_15402_in_dense_15408, glam_args)
                    __active_15402_alt_15405 = glam_release!(__active_15402_alt_15405, glam_args)
                    __active_15402_alt_15405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1), ))
                    (__D_prev_15401_prev_15415, __active_15402_alt_15405, _D_prev_15401, _active_15402, D, G, ) = kernel_2c5fa9c44dd04f8687683523a4b3a79e(_D_prev_15401, D, __D_prev_15401_prev_15415, _active_15402, G, __active_15402_alt_15405, finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1))
                    __active_15402_stored_15412 = glam_dimension_size(__active_15402_alt_15405, 1)
                    __active_15402_use_dense_15409 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_use_dense_15409, _D_prev_15401, _active_15402, D, G, ) = kernel_7ffdeacc900a42c4bda90c82ae1b1512(__active_15402_stored_15412, __active_15402_alt_15405, __D_prev_15401_prev_15415, _D_prev_15401, _active_15402, D, G, __active_15402_use_dense_15409)
                    __active_15402_stored_15412 = glam_release!(__active_15402_stored_15412, glam_args)
                    if __active_15402_use_dense_15409[]
                        _active_15402 = glam_release!(_active_15402, glam_args)
                        _active_15402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_15402_alt_15405, 0), finch_size(__active_15402_alt_15405, 1), ))
                        (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_use_dense_15409, _D_prev_15401, _active_15402, D, G, ) = kernel_9ae775b938c7404d9b5f107e90b1ae1f(__active_15402_alt_15405, __D_prev_15401_prev_15415, __active_15402_use_dense_15409, _D_prev_15401, D, G, _active_15402, finch_size(__active_15402_alt_15405, 0), finch_size(__active_15402_alt_15405, 1))
                    end
                end
                __active_15402_in_dense_15408 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_in_dense_15408, __active_15402_use_dense_15409, _D_prev_15401, _active_15402, D, G, ) = kernel_fcbe9cb772f5499abc88953af8649578(__active_15402_use_dense_15409, __D_prev_15401_prev_15415, __active_15402_alt_15405, _D_prev_15401, _active_15402, D, G, __active_15402_in_dense_15408)
                if __active_15402_use_dense_15409[]
                    __active_15402_use_dense_15409 = glam_release!(__active_15402_use_dense_15409, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_15402, 0), finch_size(G, 1), ))
                    (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_in_dense_15408, _D_prev_15401, _active_15402, D, D_new, G, ) = kernel_4422c21978314d568661f2e84af89535(_active_15402, D, _D_prev_15401, G, __D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_in_dense_15408, D_new, finch_size(_active_15402, 0), finch_size(_active_15402, 1), finch_size(G, 1))
                else
                    __active_15402_use_dense_15409 = glam_release!(__active_15402_use_dense_15409, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_15402_alt_15405, 0), finch_size(G, 1), ))
                    (__D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_in_dense_15408, _D_prev_15401, _active_15402, D, D_new, G, ) = kernel_29f55ccb072645cc8ff852bad83c9f66(__active_15402_alt_15405, D, _D_prev_15401, G, __D_prev_15401_prev_15415, __active_15402_in_dense_15408, _active_15402, D_new, finch_size(__active_15402_alt_15405, 0), finch_size(__active_15402_alt_15405, 1), finch_size(G, 1))
                end
                __D_prev_15401_changed_15418 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_15422 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_15414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_15402_alt_15405, __active_15402_in_dense_15408, _D_prev_15401, _active_15402, _changed_15414, D, G, ) = kernel_df3cedd316704806adfcd3bef1a8e230(D, D_new, _D_prev_15401, __D_prev_15401_prev_15415, __active_15402_alt_15405, __active_15402_in_dense_15408, _active_15402, G, __D_prev_15401_changed_15418, _D_changed_15422, _changed_15414, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_15401, 0), finch_size(_D_prev_15401, 1))
                __D_prev_15401_changed_15418 = glam_release!(__D_prev_15401_changed_15418, glam_args)
                __D_prev_15401_prev_15415 = glam_release!(__D_prev_15401_prev_15415, glam_args)
                _D_changed_15422 = glam_release!(_D_changed_15422, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_15414 = glam_release!(_changed_15414, glam_args)
            break
        end
        _changed_15423 = glam_release!(_changed_15423, glam_args)
        __active_15402_in_alt_15413 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15402_in_alt_15413, D, ) = kernel_7b260b6f07904d9ab9f262c700b0c59f(__active_15402_in_dense_15408, D, __active_15402_in_alt_15413)
        __active_15402_alt_15405 = glam_release!(__active_15402_alt_15405, glam_args)
        __active_15402_in_dense_15408 = glam_release!(__active_15402_in_dense_15408, glam_args)
        _D_prev_15401 = glam_release!(_D_prev_15401, glam_args)
        _active_15402 = glam_release!(_active_15402, glam_args)
        if __active_15402_in_alt_15413[]
            __active_15402_in_alt_15413 = glam_release!(__active_15402_in_alt_15413, glam_args)
        else
            __active_15402_in_alt_15413 = glam_release!(__active_15402_in_alt_15413, glam_args)
        end
        break
    end
    _changed_15432 = glam_release!(_changed_15432, glam_args)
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
