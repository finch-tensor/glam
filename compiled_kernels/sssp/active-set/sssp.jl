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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#10998 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#10998, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_2e079ff961e04fa4a79a3d6f4f78d97b(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#11025 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#11025, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a92adc6cf10845a3b2601cb0fa4d5fc9(v0,v1,v2,v3)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3[] := true
        return v3,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11002 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#11000, #init_arg#11002, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_ac34ec4bb797459aad5344807f850945(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] := finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11004 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#11000, #init_arg#11004, D, G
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
    Finch.@finch_kernel function kernel_3d4b0b9fe548473e844e244c3b03bf3c(v0,v1,v2,v3,v4,v5,v6,v8,v11)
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

# block kernel 4
# arguments: ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#11018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11001_alt#11003, ##active#11001_in_dense#11005, #D_prev#11000, #changed#11018, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7dd34e9cc9cd4d358df4d116ef037a70(v0,v1,v2,v3,v4,v5)
        v4[] := true
        v5[] := true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 5
# arguments: #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#11011 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11001_alt#11003, ##active#11001_in_dense#11005, #D_prev#11000, #active#11001, #changed#11011, D, G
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
    Finch.@finch_kernel function kernel_2fca9283c6a644518cf2bc337a3a4add(v0,v1,v2,v3,v4,v5,v6,v7,v8,v11,v13,v14)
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

# block kernel 6
# arguments: #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_in_dense#11005, #D_prev#11000, #active#11001, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_285552fc370341769475e62d12986fbb(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 7
# arguments: #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_nnz#11008 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11001_use_dense#11006 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11001_to_sparse#11007 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_to_sparse#11007, ##active#11001_use_dense#11006, #D_prev#11000, #active#11001, D, G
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
    Finch.@finch_kernel function kernel_27bf1d9f3f95494fa763914dda4aecf2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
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

# block kernel 8
# arguments: #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_use_dense#11006 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_use_dense#11006, #D_prev#11000, #active#11001, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_e1b364df9ba64647a6cd9942ac790a61(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            if !isequal(v0[v14],Inf)
                v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 9
# arguments: #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, #D_prev#11000, #active#11001, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_d8d8756199ee4fce862f2d8f41aec950(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            if !isequal(ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf),Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf)
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 10
# arguments: ##active#11001_stored#11009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11001_use_dense#11006 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_use_dense#11006, #D_prev#11000, #active#11001, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4fa7054c555943a7858b9ac6c57e72d0(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 11
# arguments: ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_use_dense#11006 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_use_dense#11006, #D_prev#11000, #active#11001, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_8b6dec5e914347c79b79e45132dc6b80(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 12
# arguments: ##active#11001_use_dense#11006 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_in_dense#11005, ##active#11001_use_dense#11006, #D_prev#11000, #active#11001, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8c99980bc20a49a58f82b18749405e88(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 13
# arguments: #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_in_dense#11005, #D_prev#11000, #active#11001, D, D_new, G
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
    Finch.@finch_kernel function kernel_8488dce8015841cc91b1af94c07eded2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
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

# block kernel 14
# arguments: ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#11000_prev#11012, ##active#11001_alt#11003, ##active#11001_in_dense#11005, #D_prev#11000, #active#11001, D, D_new, G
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
    Finch.@finch_kernel function kernel_a9874149fe0f4ce79bb4d0a1b3e0fe83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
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

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#11000_prev#11012 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_alt#11003 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#11001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#11000_changed#11014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#11017 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#11011 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11001_alt#11003, ##active#11001_in_dense#11005, #D_prev#11000, #active#11001, #changed#11011, D, G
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
    Finch.@finch_kernel function kernel_dfcd526c287a4026abbe2bf63becc120(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 16
# arguments: ##active#11001_in_dense#11005 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11001_in_alt#11010 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#11001_in_alt#11010, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3ac485d5abb941b994e6d5d86524d594(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function sssp(G, source)
    local _init_arg_10998, D, _changed_11025, _D_prev_11000, _init_arg_11002, _active_11001, D_new, _init_arg_11004, __active_11001_alt_11003, __active_11001_in_dense_11005, _changed_11018, _changed_11011, __D_prev_11000_prev_11012, __active_11001_nnz_11008, __active_11001_use_dense_11006, __active_11001_to_sparse_11007, __active_11001_stored_11009, __D_prev_11000_changed_11014, _D_changed_11017, __active_11001_in_alt_11010
    glam_args = (G, source, )
    _init_arg_10998 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_10998, G, source, ) = kernel_2e079ff961e04fa4a79a3d6f4f78d97b(G, source, _init_arg_10998)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_10998[]))), Int(_init_arg_10998[])))
    _init_arg_10998 = glam_release!(_init_arg_10998, glam_args)
    _changed_11025 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_11025, D, G, ) = kernel_a92adc6cf10845a3b2601cb0fa4d5fc9(D, source, G, _changed_11025)
    while _changed_11025[]
        _changed_11025 = glam_release!(_changed_11025, glam_args)
        _D_prev_11000 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_11002 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_11000, _init_arg_11002, D, G, ) = kernel_ac34ec4bb797459aad5344807f850945(D, G, _D_prev_11000, _init_arg_11002, finch_size(D, 0))
        _active_11001 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11002[]))), Int(_init_arg_11002[])))
        _init_arg_11002 = glam_release!(_init_arg_11002, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_11004 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_11000, _init_arg_11004, D, G, ) = kernel_3d4b0b9fe548473e844e244c3b03bf3c(D, G, _active_11001, _D_prev_11000, D_new, _init_arg_11004, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_11001 = glam_release!(_active_11001, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_11001_alt_11003 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11004[]))), Int(_init_arg_11004[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11004[])), Finch.PlusOneVector(Int64[])))
        _init_arg_11004 = glam_release!(_init_arg_11004, glam_args)
        __active_11001_in_dense_11005 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_11018 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_11001_alt_11003, __active_11001_in_dense_11005, _D_prev_11000, _changed_11018, D, G, ) = kernel_7dd34e9cc9cd4d358df4d116ef037a70(__active_11001_alt_11003, _D_prev_11000, D, G, __active_11001_in_dense_11005, _changed_11018)
        while _changed_11018[]
            _changed_11018 = glam_release!(_changed_11018, glam_args)
            _active_11001 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_11000, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_11000, 0), ))
            _changed_11011 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_11001_alt_11003, __active_11001_in_dense_11005, _D_prev_11000, _active_11001, _changed_11011, D, G, ) = kernel_2fca9283c6a644518cf2bc337a3a4add(_D_prev_11000, D, G, __active_11001_alt_11003, __active_11001_in_dense_11005, _active_11001, D_new, _changed_11011, finch_size(_D_prev_11000, 0), finch_size(G, 1), finch_size(_active_11001, 0), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            while _changed_11011[]
                _changed_11011 = glam_release!(_changed_11011, glam_args)
                __D_prev_11000_prev_11012 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_11000, 0), ))
                (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_in_dense_11005, _D_prev_11000, _active_11001, D, G, ) = kernel_285552fc370341769475e62d12986fbb(_D_prev_11000, __active_11001_alt_11003, __active_11001_in_dense_11005, _active_11001, D, G, __D_prev_11000_prev_11012, finch_size(_D_prev_11000, 0))
                if __active_11001_in_dense_11005[]
                    __active_11001_in_dense_11005 = glam_release!(__active_11001_in_dense_11005, glam_args)
                    _active_11001 = glam_release!(_active_11001, glam_args)
                    _active_11001 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_11000, 0), ))
                    __active_11001_nnz_11008 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_11001_use_dense_11006 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_11001_to_sparse_11007 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_to_sparse_11007, __active_11001_use_dense_11006, _D_prev_11000, _active_11001, D, G, ) = kernel_27bf1d9f3f95494fa763914dda4aecf2(_D_prev_11000, D, __D_prev_11000_prev_11012, __active_11001_alt_11003, G, _active_11001, __active_11001_nnz_11008, __active_11001_use_dense_11006, __active_11001_to_sparse_11007, finch_size(_D_prev_11000, 0), finch_size(_active_11001, 0))
                    __active_11001_nnz_11008 = glam_release!(__active_11001_nnz_11008, glam_args)
                    if __active_11001_to_sparse_11007[]
                        __active_11001_to_sparse_11007 = glam_release!(__active_11001_to_sparse_11007, glam_args)
                        __active_11001_alt_11003 = glam_release!(__active_11001_alt_11003, glam_args)
                        __active_11001_alt_11003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_11001, 0), ))
                        (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_use_dense_11006, _D_prev_11000, _active_11001, D, G, ) = kernel_e1b364df9ba64647a6cd9942ac790a61(_active_11001, __D_prev_11000_prev_11012, __active_11001_use_dense_11006, _D_prev_11000, D, G, __active_11001_alt_11003, finch_size(_active_11001, 0))
                    else
                        __active_11001_to_sparse_11007 = glam_release!(__active_11001_to_sparse_11007, glam_args)
                    end
                else
                    __active_11001_in_dense_11005 = glam_release!(__active_11001_in_dense_11005, glam_args)
                    __active_11001_alt_11003 = glam_release!(__active_11001_alt_11003, glam_args)
                    __active_11001_alt_11003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_11000, 0), ))
                    (__D_prev_11000_prev_11012, __active_11001_alt_11003, _D_prev_11000, _active_11001, D, G, ) = kernel_d8d8756199ee4fce862f2d8f41aec950(_D_prev_11000, D, __D_prev_11000_prev_11012, _active_11001, G, __active_11001_alt_11003, finch_size(_D_prev_11000, 0))
                    __active_11001_stored_11009 = glam_dimension_size(__active_11001_alt_11003, 0)
                    __active_11001_use_dense_11006 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_use_dense_11006, _D_prev_11000, _active_11001, D, G, ) = kernel_4fa7054c555943a7858b9ac6c57e72d0(__active_11001_stored_11009, __active_11001_alt_11003, __D_prev_11000_prev_11012, _D_prev_11000, _active_11001, D, G, __active_11001_use_dense_11006)
                    __active_11001_stored_11009 = glam_release!(__active_11001_stored_11009, glam_args)
                    if __active_11001_use_dense_11006[]
                        _active_11001 = glam_release!(_active_11001, glam_args)
                        _active_11001 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_11001_alt_11003, 0), ))
                        (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_use_dense_11006, _D_prev_11000, _active_11001, D, G, ) = kernel_8b6dec5e914347c79b79e45132dc6b80(__active_11001_alt_11003, __D_prev_11000_prev_11012, __active_11001_use_dense_11006, _D_prev_11000, D, G, _active_11001, finch_size(__active_11001_alt_11003, 0))
                    end
                end
                __active_11001_in_dense_11005 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_in_dense_11005, __active_11001_use_dense_11006, _D_prev_11000, _active_11001, D, G, ) = kernel_8c99980bc20a49a58f82b18749405e88(__active_11001_use_dense_11006, __D_prev_11000_prev_11012, __active_11001_alt_11003, _D_prev_11000, _active_11001, D, G, __active_11001_in_dense_11005)
                if __active_11001_use_dense_11006[]
                    __active_11001_use_dense_11006 = glam_release!(__active_11001_use_dense_11006, glam_args)
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_in_dense_11005, _D_prev_11000, _active_11001, D, D_new, G, ) = kernel_8488dce8015841cc91b1af94c07eded2(_active_11001, D, _D_prev_11000, G, __D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_in_dense_11005, D_new, finch_size(_active_11001, 0), finch_size(G, 1))
                else
                    __active_11001_use_dense_11006 = glam_release!(__active_11001_use_dense_11006, glam_args)
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (__D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_in_dense_11005, _D_prev_11000, _active_11001, D, D_new, G, ) = kernel_a9874149fe0f4ce79bb4d0a1b3e0fe83(__active_11001_alt_11003, D, _D_prev_11000, G, __D_prev_11000_prev_11012, __active_11001_in_dense_11005, _active_11001, D_new, finch_size(__active_11001_alt_11003, 0), finch_size(G, 1))
                end
                __D_prev_11000_changed_11014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_11017 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_11011 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_11001_alt_11003, __active_11001_in_dense_11005, _D_prev_11000, _active_11001, _changed_11011, D, G, ) = kernel_dfcd526c287a4026abbe2bf63becc120(D, D_new, _D_prev_11000, __D_prev_11000_prev_11012, __active_11001_alt_11003, __active_11001_in_dense_11005, _active_11001, G, __D_prev_11000_changed_11014, _D_changed_11017, _changed_11011, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_11000, 0))
                __D_prev_11000_changed_11014 = glam_release!(__D_prev_11000_changed_11014, glam_args)
                __D_prev_11000_prev_11012 = glam_release!(__D_prev_11000_prev_11012, glam_args)
                _D_changed_11017 = glam_release!(_D_changed_11017, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_11011 = glam_release!(_changed_11011, glam_args)
            break
        end
        _changed_11018 = glam_release!(_changed_11018, glam_args)
        __active_11001_in_alt_11010 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_11001_in_alt_11010, D, ) = kernel_3ac485d5abb941b994e6d5d86524d594(__active_11001_in_dense_11005, D, __active_11001_in_alt_11010)
        __active_11001_alt_11003 = glam_release!(__active_11001_alt_11003, glam_args)
        __active_11001_in_dense_11005 = glam_release!(__active_11001_in_dense_11005, glam_args)
        _D_prev_11000 = glam_release!(_D_prev_11000, glam_args)
        _active_11001 = glam_release!(_active_11001, glam_args)
        if __active_11001_in_alt_11010[]
            __active_11001_in_alt_11010 = glam_release!(__active_11001_in_alt_11010, glam_args)
        else
            __active_11001_in_alt_11010 = glam_release!(__active_11001_in_alt_11010, glam_args)
        end
        break
    end
    _changed_11025 = glam_release!(_changed_11025, glam_args)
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
