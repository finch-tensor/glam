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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#15695 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15695, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_fa942b1f238e48d1809c0155aff81aa9(v0,v1,v2,v3,v4,v5)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#15676 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15677 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15674, #init_arg#15676, #init_arg#15677, D, G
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

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#15679 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15680 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15674, #active#15675, #init_arg#15679, #init_arg#15680, D, G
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

# block kernel 3
# arguments: ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_in_dense#15681 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15675_alt#15678, ##active#15675_in_dense#15681, #D_prev#15674, #active#15675, #changed#15686, D, G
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

# block kernel 4
# arguments: #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_est#15683 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15675_use_dense#15682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_use_dense#15682, #D_prev#15674, #active#15675, D, G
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

# block kernel 5
# arguments: #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_use_dense#15682 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_use_dense#15682, #D_prev#15674, #active#15675, D, G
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

# block kernel 6
# arguments: #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, #D_prev#15674, #active#15675, D, G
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

# block kernel 7
# arguments: ##active#15675_stored#15684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_use_dense#15682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_use_dense#15682, #D_prev#15674, #active#15675, D, G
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

# block kernel 8
# arguments: ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_use_dense#15682 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_use_dense#15682, #D_prev#15674, #active#15675, D, G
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

# block kernel 9
# arguments: ##active#15675_use_dense#15682 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_in_dense#15681 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_in_dense#15681, ##active#15675_use_dense#15682, #D_prev#15674, #active#15675, D, G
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

# block kernel 10
# arguments: #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_in_dense#15681 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_in_dense#15681, #D_prev#15674, #active#15675, D, D_new, G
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

# block kernel 11
# arguments: ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_in_dense#15681 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15674_prev#15687, ##active#15675_alt#15678, ##active#15675_in_dense#15681, #D_prev#15674, #active#15675, D, D_new, G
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

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15674 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_prev#15687 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_alt#15678 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_in_dense#15681 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15675 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15674_changed#15690 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15694 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15675_alt#15678, ##active#15675_in_dense#15681, #D_prev#15674, #active#15675, #changed#15686, D, G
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

# block kernel 13
# arguments: ##active#15675_in_dense#15681 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#15675_in_alt#15685 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15675_in_alt#15685, D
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

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))

function multi_source_sssp(G, S)
    local D, _changed_15695, _D_prev_15674, _init_arg_15676, _init_arg_15677, _active_15675, D_new, _init_arg_15679, _init_arg_15680, __active_15675_alt_15678, __active_15675_in_dense_15681, _changed_15686, __D_prev_15674_prev_15687, __active_15675_est_15683, __active_15675_use_dense_15682, __active_15675_stored_15684, __D_prev_15674_changed_15690, _D_changed_15694, __active_15675_in_alt_15685
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_15695 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_15695, D, G, ) = kernel_fa942b1f238e48d1809c0155aff81aa9(S, G, D, _changed_15695, finch_size(S, 0), finch_size(S, 1))
    while _changed_15695[]
        _changed_15695 = glam_release!(_changed_15695, glam_args)
        _D_prev_15674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_15676 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_15677 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_15674, _init_arg_15676, _init_arg_15677, D, G, ) = kernel_a11cbf86dffb41f89a426934c3969bef(D, G, _D_prev_15674, _init_arg_15676, _init_arg_15677, finch_size(D, 0), finch_size(D, 1))
        _active_15675 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15676[]) * Int(_init_arg_15677[]))), Int(_init_arg_15677[])), Int(_init_arg_15676[])))
        _init_arg_15676 = glam_release!(_init_arg_15676, glam_args)
        _init_arg_15677 = glam_release!(_init_arg_15677, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_15679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_15680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_15674, _active_15675, _init_arg_15679, _init_arg_15680, D, G, ) = kernel_c27dc30cc0674c1db81a3f4685e5e075(D, G, _active_15675, _D_prev_15674, D_new, _init_arg_15679, _init_arg_15680, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        D_new = glam_release!(D_new, glam_args)
        __active_15675_alt_15678 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15679[]) * Int(_init_arg_15680[]))), Int(_init_arg_15680[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_15679[]) + 1)), zeros(Bool, Int(_init_arg_15679[]) * Int(_init_arg_15680[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_15679[])))
        _init_arg_15679 = glam_release!(_init_arg_15679, glam_args)
        _init_arg_15680 = glam_release!(_init_arg_15680, glam_args)
        __active_15675_in_dense_15681 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_15686 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15675_alt_15678, __active_15675_in_dense_15681, _D_prev_15674, _active_15675, _changed_15686, D, G, ) = kernel_5e194a9b89484604a7022a87460aca96(__active_15675_alt_15678, _D_prev_15674, _active_15675, D, G, __active_15675_in_dense_15681, _changed_15686)
        while _changed_15686[]
            _changed_15686 = glam_release!(_changed_15686, glam_args)
            __D_prev_15674_prev_15687 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1), ))
            __active_15675_est_15683 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __active_15675_use_dense_15682 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_use_dense_15682, _D_prev_15674, _active_15675, D, G, ) = kernel_7d469b4aebec4f8aae7e5729e44c830a(_D_prev_15674, __active_15675_alt_15678, _active_15675, D, G, __D_prev_15674_prev_15687, __active_15675_est_15683, __active_15675_use_dense_15682, finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1))
            __active_15675_est_15683 = glam_release!(__active_15675_est_15683, glam_args)
            __active_15675_in_dense_15681 = glam_release!(__active_15675_in_dense_15681, glam_args)
            if __active_15675_use_dense_15682[]
                _active_15675 = glam_release!(_active_15675, glam_args)
                _active_15675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1), ))
                (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_use_dense_15682, _D_prev_15674, _active_15675, D, G, ) = kernel_4bb632bb44a944c6bd273bcede756f57(_D_prev_15674, D, __D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_use_dense_15682, G, _active_15675, finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1))
            else
                __active_15675_alt_15678 = glam_release!(__active_15675_alt_15678, glam_args)
                __active_15675_alt_15678 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1), ))
                (__D_prev_15674_prev_15687, __active_15675_alt_15678, _D_prev_15674, _active_15675, D, G, ) = kernel_2bed5ce406a141fdac5ed2a1f3ddc34c(_D_prev_15674, D, __D_prev_15674_prev_15687, _active_15675, G, __active_15675_alt_15678, finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1))
                __active_15675_use_dense_15682 = glam_release!(__active_15675_use_dense_15682, glam_args)
                __active_15675_stored_15684 = glam_dimension_size(__active_15675_alt_15678, 1)
                __active_15675_use_dense_15682 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_use_dense_15682, _D_prev_15674, _active_15675, D, G, ) = kernel_0909515e5c754befa4bd07be0fc90032(__active_15675_stored_15684, __active_15675_alt_15678, __D_prev_15674_prev_15687, _D_prev_15674, _active_15675, D, G, __active_15675_use_dense_15682)
                __active_15675_stored_15684 = glam_release!(__active_15675_stored_15684, glam_args)
                if __active_15675_use_dense_15682[]
                    _active_15675 = glam_release!(_active_15675, glam_args)
                    _active_15675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_15675_alt_15678, 0), finch_size(__active_15675_alt_15678, 1), ))
                    (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_use_dense_15682, _D_prev_15674, _active_15675, D, G, ) = kernel_2fa2572ee93842e591e113efd567f01c(__active_15675_alt_15678, __D_prev_15674_prev_15687, __active_15675_use_dense_15682, _D_prev_15674, D, G, _active_15675, finch_size(__active_15675_alt_15678, 0), finch_size(__active_15675_alt_15678, 1))
                end
            end
            __active_15675_in_dense_15681 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_in_dense_15681, __active_15675_use_dense_15682, _D_prev_15674, _active_15675, D, G, ) = kernel_b84b2ec451c945f4816417ba6d747d37(__active_15675_use_dense_15682, __D_prev_15674_prev_15687, __active_15675_alt_15678, _D_prev_15674, _active_15675, D, G, __active_15675_in_dense_15681)
            if __active_15675_use_dense_15682[]
                __active_15675_use_dense_15682 = glam_release!(__active_15675_use_dense_15682, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_15675, 0), finch_size(G, 1), ))
                (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_in_dense_15681, _D_prev_15674, _active_15675, D, D_new, G, ) = kernel_a1ccc8cb825c4b3a888435f446f869bf(_active_15675, D, _D_prev_15674, G, __D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_in_dense_15681, D_new, finch_size(_active_15675, 0), finch_size(_active_15675, 1), finch_size(G, 1))
            else
                __active_15675_use_dense_15682 = glam_release!(__active_15675_use_dense_15682, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_15675_alt_15678, 0), finch_size(G, 1), ))
                (__D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_in_dense_15681, _D_prev_15674, _active_15675, D, D_new, G, ) = kernel_2486b86514e247ee8f45388d0a41bc26(__active_15675_alt_15678, D, _D_prev_15674, G, __D_prev_15674_prev_15687, __active_15675_in_dense_15681, _active_15675, D_new, finch_size(__active_15675_alt_15678, 0), finch_size(__active_15675_alt_15678, 1), finch_size(G, 1))
            end
            __D_prev_15674_changed_15690 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_changed_15694 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_15686 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_15675_alt_15678, __active_15675_in_dense_15681, _D_prev_15674, _active_15675, _changed_15686, D, G, ) = kernel_f98222e03186476c89e326741688f4c2(D, D_new, _D_prev_15674, __D_prev_15674_prev_15687, __active_15675_alt_15678, __active_15675_in_dense_15681, _active_15675, G, __D_prev_15674_changed_15690, _D_changed_15694, _changed_15686, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_15674, 0), finch_size(_D_prev_15674, 1))
            __D_prev_15674_changed_15690 = glam_release!(__D_prev_15674_changed_15690, glam_args)
            __D_prev_15674_prev_15687 = glam_release!(__D_prev_15674_prev_15687, glam_args)
            _D_changed_15694 = glam_release!(_D_changed_15694, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_15686 = glam_release!(_changed_15686, glam_args)
        __active_15675_in_alt_15685 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15675_in_alt_15685, D, ) = kernel_0540a052b61549cd96c126e2a5ce29cf(__active_15675_in_dense_15681, D, __active_15675_in_alt_15685)
        __active_15675_alt_15678 = glam_release!(__active_15675_alt_15678, glam_args)
        __active_15675_in_dense_15681 = glam_release!(__active_15675_in_dense_15681, glam_args)
        _D_prev_15674 = glam_release!(_D_prev_15674, glam_args)
        _active_15675 = glam_release!(_active_15675, glam_args)
        if __active_15675_in_alt_15685[]
            __active_15675_in_alt_15685 = glam_release!(__active_15675_in_alt_15685, glam_args)
        else
            __active_15675_in_alt_15685 = glam_release!(__active_15675_in_alt_15685, glam_args)
        end
        break
    end
    _changed_15695 = glam_release!(_changed_15695, glam_args)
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
