module Glam_kcore_all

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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#2126 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2126, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_39f12159a61d49169d25b30e84c4f295(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2128 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2128, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_435d6bd78c3e4dce9065f9b1f2da4181(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
        v2 .= 0
        for v12 = 1:v7
            for v13 = 1:v8
                v2[v12] += v0[v13,v12]
            end
        end
        v3 .= false
        for v14 = 1:v10
            v3[v14] <<Finch.initwrite(false)>>= (v2[v14] > 0)
        end
        v4 .= 0
        for v15 = 1:v11
            v4[] += v3[v15]
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#2128 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2149_staged#2216 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#2149, #condition#2128, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_6fe7fc62555843529b65579940d97a4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v16,v17)
        v8 .= false
        for v18 = 1:v9
            for v19 = 1:v10
                if !isequal(v0[v19,v18],false)
                    v8[v18,v19] <<Finch.initwrite(false)>>= v0[v19,v18]
                end
            end
        end
        v7 .= false
        for v20 = 1:v16
            for v21 = 1:v17
                if !isequal(v8[v21,v20],false)
                    v7[v21,v20] <<Finch.initwrite(false)>>= v8[v21,v20]
                end
            end
        end
        return v7,v1,v0,v2,v3,v4,v5,v6
    end
end)

# block kernel 3
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2129 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2131 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #condition#2129, #init_arg#2131, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_1c347a99f6c540e3bd17902a9baab67c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        v0[] += 1
        v13 .= false
        for v25 = 1:v17
            if !isequal(isequal(v1[v25],v0[]),false)
                v13[v25] <<Finch.initwrite(false)>>= isequal(v1[v25],v0[])
            end
        end
        v14 .= 0
        for v26 = 1:v24
            v14[] += v13[v26]
        end
        for v27 = 1:v18
            if v2[v27]
                v3[v27] := v0[]
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v16,v11,v3,v1,v13,v14,v0,v2,v12
    end
end)

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#2129 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#2139 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #condition#2129, #init_arg#2139, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a43954ccdb5548d4acea119204e79041(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 5
# arguments: ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#2129 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #condition#2129, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_39d371ce82ee4b6282f2106ab0bb8ac7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 6
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#2120 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_93f89ad48f874b9eb1a04c60d13fa3c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 7
# arguments: #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2153 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2154 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2155 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #push_pull_condition#2155, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_289bff156d9648b48e4e518937a0e208(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 8
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_e975d15947124ffa80a752ae1135cafe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v18,v16,v2,v17
    end
end)

# block kernel 9
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b4d86d4e9fcd450085d2691fbb78e042(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v18,v16,v2,v17
    end
end)

# block kernel 10
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2129 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #condition#2129, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_df06084eaf8a480987bde7b50d9dcb4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
        v18 .= 0
        for v34 = 1:v22
            v18[v34] <<Finch.initwrite(0)>>= ifelse(v0[v34],(v1[v34] - v2[v34]),0)
        end
        v19 .= false
        for v35 = 1:v22
            if !isequal(Finch.and(v0[v35],(v18[v35] <= v3[])),false)
                v19[v35] <<Finch.initwrite(false)>>= Finch.and(v0[v35],(v18[v35] <= v3[]))
            end
        end
        v20 .= 0
        for v36 = 1:v33
            v20[] += v19[v36]
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v18,v19,v20,v3,v0,v17
    end
end)

# block kernel 11
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#2120 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c0d41682b9f14bc28c462570dd9e143f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#2135 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#2134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_to_sparse#2134, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_86b28156827e4a1883033fa2bf04018b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.01 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 13
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_51bb9ac8a3c64ca790febb91ecd59b71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            if !isequal(v0[v28],false)
                v17[v28] <<Finch.initwrite(false)>>= v0[v28]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 14
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_9f82f378dcff47dabd93abd8adf6979f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 15
# arguments: #remaining_stored#2136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_efbbf01de5b842aca89d3a980283376f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 16
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_776280c3602f49a5897a8b59d8748dbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#2135 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#2134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_to_sparse#2134, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_67ecd867af0c40038f04a09c24a75653(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.01 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 18
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_51bb9ac8a3c64ca790febb91ecd59b71

# block kernel 19
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_9376cc651e3c477b94ddd42e4196ad97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 20
# arguments: #remaining_stored#2136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_efbbf01de5b842aca89d3a980283376f

# block kernel 21
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_776280c3602f49a5897a8b59d8748dbf

# block kernel 22
# arguments: #remaining_use_dense#2133 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, #remaining_use_dense#2133, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_17dffc19f84f4d7ab879e19163a2445d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 23
# arguments: #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2161 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #push_pull_condition#2161, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e0bfcb5f0184e1b8020d7f734d1f1fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 24
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_a93712f1b6604c58877803d81334a9e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[v31],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v0,v9,v10,v11,v12,v13,v14,v18,v15,v16,v2,v17
    end
end)

# block kernel 25
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_84850158a54d40a1b81234990be47d7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v1,v13,v14,v18,v15,v16,v2,v17
    end
end)

# block kernel 26
# arguments: #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#2163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2168 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #push_pull_condition#2168, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_537badb4f64a46f7afc1c9ee6b06d665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 27
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_26ac654bd77b4e46b2d8af5655b5df5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v18,v0,v16,v2,v17
    end
end)

# block kernel 28
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_60e0a7253c504809b623bfe5e2f3b85c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v18,v0,v16,v2,v17
    end
end)

# block kernel 29
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #degree#2121, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_b58fb7756f97410ba515b9e46eb378f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        v19 .= 0
        for v32 = 1:v20
            v19[v32] <<Finch.initwrite(0)>>= ifelse(v0[v32],(v1[v32] - v2[v32]),0)
        end
        v1 .= 0
        for v33 = 1:v31
            v1[v33] <<Finch.initwrite(0)>>= v19[v33]
        end
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v12,v13,v14,v15,v1,v16,v17,v0,v18
    end
end)

# block kernel 30
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#2143 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#2141 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2142 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_to_sparse#2142, #frontier_use_dense#2141, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_0721371c564d46cabb5685486fef6950(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.01 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 31
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2141 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_use_dense#2141, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_2fa993501885478e945e343c011d567e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            if !isequal(v0[v28],false)
                v17[v28] <<Finch.initwrite(false)>>= v0[v28]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v17,v14,v15,v16
    end
end)

# block kernel 32
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_9aee1fc28f314f53a094b4882c1703f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v29 = 1:v18
            if !isequal(Finch.and(v0[v29],(v1[v29] <= v2[])),false)
                v17[v29] <<Finch.initwrite(false)>>= Finch.and(v0[v29],(v1[v29] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v2,v0,v16
    end
end)

# block kernel 33
# arguments: #frontier_stored#2144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#2141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_use_dense#2141, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4424a4793e854803a5dcf1d6a1a37d8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 34
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2141 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_use_dense#2141, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_0bf85b4553a54491839b6d5af78af0b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 35
# arguments: #frontier_use_dense#2141 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6ebc06229fae4172ad0f7f1c6dd4f240(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 36
# arguments: #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#2130_stored#2170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2173 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2175 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #push_pull_condition#2175, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6a46d9449d43479eab2ee98d9894ec3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 37
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_356eb7bd960f4b6fa8a40954e924697f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[v31],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v0,v9,v2,v10,v11,v12,v13,v18,v14,v15,v16,v17
    end
end)

# block kernel 38
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_ee11b57c93d9457594ebe0d27d51ceea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[Finch.follow(v31)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v2,v11,v1,v12,v13,v18,v14,v15,v16,v17
    end
end)

# block kernel 39
# arguments: #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#2130_stored#2177 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#2178 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#2181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #push_pull_condition#2183, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_691215ec8d7b49e9885e9d5d2df859cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 40
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c14ed5208e5041f5abd2d8aeee8cd3d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v2,v11,v12,v13,v14,v18,v0,v15,v16,v17
    end
end)

# block kernel 41
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_2debebccd6544d41814a3564f28f7165(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[Finch.follow(v31)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v2,v12,v1,v13,v14,v18,v0,v15,v16,v17
    end
end)

# block kernel 42
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #degree#2121, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_5e671aef8e5f496ea3eeb17f97147d74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        v19 .= 0
        for v32 = 1:v20
            v19[v32] <<Finch.initwrite(0)>>= ifelse(v0[v32],(v1[v32] - v2[v32]),0)
        end
        v1 .= 0
        for v33 = 1:v31
            v1[v33] <<Finch.initwrite(0)>>= v19[v33]
        end
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v0,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 43
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#2147 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#2145 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#2146 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_to_sparse#2146, #frontier_use_dense#2145, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_e6cbd2167ffc4c82bdfa5a8aa2550466(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.01 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 44
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2145 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_use_dense#2145, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_2fa993501885478e945e343c011d567e

# block kernel 45
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#2121 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_f6c9f18bb16e4524b8610f58ef3998b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v29 = 1:v18
            if !isequal(Finch.and(v0[v29],(v1[v29] <= v2[])),false)
                v17[v29] <<Finch.initwrite(false)>>= Finch.and(v0[v29],(v1[v29] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v17,v2,v15,v16
    end
end)

# block kernel 46
# arguments: #frontier_stored#2148 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#2145 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_use_dense#2145, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_4424a4793e854803a5dcf1d6a1a37d8e

# block kernel 47
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#2145 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_use_dense#2145, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0bf85b4553a54491839b6d5af78af0b0

# block kernel 48
# arguments: #frontier_use_dense#2145 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_6ebc06229fae4172ad0f7f1c6dd4f240

# block kernel 49
# arguments: #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_5f66ccb61a4f429b8b8933e59250f260(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_8d92edfa548d4a42865ed4823dc20be0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 51
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#2138 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2129 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #condition#2129, #frontier_alt#2138, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_dense#2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_675d9f8349f24ef5b36424bec555562a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 52
# arguments: #remaining_in_dense#2132 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#2137 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_in_dense#2140, #remaining_alt#2130, #remaining_in_alt#2137, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0192eb4fcf5f439ab69c5e96fd4a880c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: #remaining_alt#2130 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#2140 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #frontier_in_dense#2140, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_0818fdc2fea14acabe0ced3855cae772(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 54
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#2149_stored#2151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2156_stored#2157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2162_stored#2164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2169_stored#2171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2176_stored#2179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2149 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#2128 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2149_stored#2151, ##G_T#2156_stored#2157, ##G_T#2162_stored#2164, ##G_T#2169_stored#2171, ##G_T#2176_stored#2179, #G_T#2149, #G_stored#2152, #condition#2128, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bbe8c5291a1441fd993e84384949d8dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8()))

function kcore_all(G)
    local _init_arg_2126, decomp, degree, remaining, remaining_count, k, _condition_2128, __G_T_2149_found_2184, _G_T_2149, __G_T_2149_staged_2216, _G_stored_2152, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, frontier, frontier_count, _condition_2129, _init_arg_2131, _remaining_alt_2130, _remaining_in_dense_2132, _init_arg_2139, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_count_2120, _frontier_stored_2150, _push_pull_cost_2153, _push_pull_cost_2154, _push_pull_condition_2155, delta, _degree_2121, _remaining_nnz_2135, _remaining_use_dense_2133, _remaining_to_sparse_2134, _remaining_stored_2136, _push_pull_cost_2159, _push_pull_cost_2160, _push_pull_condition_2161, _frontier_stored_2163, _push_pull_cost_2166, _push_pull_cost_2167, _push_pull_condition_2168, _frontier_nnz_2143, _frontier_use_dense_2141, _frontier_to_sparse_2142, _frontier_stored_2144, __remaining_alt_2130_stored_2170, _push_pull_cost_2173, _push_pull_cost_2174, _push_pull_condition_2175, __remaining_alt_2130_stored_2177, _frontier_stored_2178, _push_pull_cost_2181, _push_pull_cost_2182, _push_pull_condition_2183, _frontier_nnz_2147, _frontier_use_dense_2145, _frontier_to_sparse_2146, _frontier_stored_2148, _remaining_in_alt_2137
    glam_args = (G, )
    _init_arg_2126 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2126, G, ) = kernel_39f12159a61d49169d25b30e84c4f295(G, _init_arg_2126)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_2126[]))), Int(_init_arg_2126[])))
    _init_arg_2126 = glam_release!(_init_arg_2126, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_2128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_2128, G, decomp, degree, k, remaining, remaining_count, ) = kernel_435d6bd78c3e4dce9065f9b1f2da4181(G, decomp, degree, remaining, remaining_count, k, _condition_2128, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    __G_T_2149_found_2184 = glam_has_transpose(G, (1, 0,))
    if __G_T_2149_found_2184[]
        __G_T_2149_found_2184 = glam_release!(__G_T_2149_found_2184, glam_args)
        _G_T_2149 = glam_transpose(G, (1, 0,))
    else
        __G_T_2149_found_2184 = glam_release!(__G_T_2149_found_2184, glam_args)
        _G_T_2149 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
        __G_T_2149_staged_2216 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
        (_G_T_2149, _condition_2128, G, decomp, degree, k, remaining, remaining_count, ) = kernel_6fe7fc62555843529b65579940d97a4b(G, _condition_2128, decomp, degree, k, remaining, remaining_count, _G_T_2149, __G_T_2149_staged_2216, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2149_staged_2216, 0), finch_size(__G_T_2149_staged_2216, 1))
        __G_T_2149_staged_2216 = glam_release!(__G_T_2149_staged_2216, glam_args)
    end
    _G_stored_2152 = glam_dimension_size(G, 1)
    __G_T_2149_stored_2151 = glam_dimension_size(_G_T_2149, 1)
    __G_T_2156_stored_2157 = glam_dimension_size(_G_T_2149, 1)
    __G_T_2162_stored_2164 = glam_dimension_size(_G_T_2149, 1)
    __G_T_2169_stored_2171 = glam_dimension_size(_G_T_2149, 1)
    __G_T_2176_stored_2179 = glam_dimension_size(_G_T_2149, 1)
    while _condition_2128[]
        _condition_2128 = glam_release!(_condition_2128, glam_args)
        frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_2129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_2131 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _init_arg_2131, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_1c347a99f6c540e3bd17902a9baab67c(k, degree, remaining, decomp, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, G, remaining_count, frontier, frontier_count, _condition_2129, _init_arg_2131, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_2130 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2131[]))), Int(_init_arg_2131[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_2131[])), Finch.PlusOneVector(Int64[])))
        _init_arg_2131 = glam_release!(_init_arg_2131, glam_args)
        _remaining_in_dense_2132 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_2139 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _init_arg_2139, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_a43954ccdb5548d4acea119204e79041(frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _remaining_alt_2130, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_2132, _init_arg_2139)
        _frontier_alt_2138 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_2139[]))), Int(_init_arg_2139[])))
        _init_arg_2139 = glam_release!(_init_arg_2139, glam_args)
        _frontier_in_dense_2140 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_39d371ce82ee4b6282f2106ab0bb8ac7(__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_2140)
        while _condition_2129[]
            _condition_2129 = glam_release!(_condition_2129, glam_args)
            _remaining_count_2120 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_93f89ad48f874b9eb1a04c60d13fa3c1(remaining_count, frontier_count, remaining, frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, _remaining_count_2120, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_2150 = glam_dimension_size(frontier, 0)
            _push_pull_cost_2153 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
            _push_pull_cost_2154 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
            _push_pull_condition_2155 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _push_pull_condition_2155, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_289bff156d9648b48e4e518937a0e208(_G_T_2149, remaining, _frontier_stored_2150, __G_T_2149_stored_2151, G, _G_stored_2152, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining_count, _push_pull_cost_2153, _push_pull_cost_2154, _push_pull_condition_2155)
            _frontier_stored_2150 = glam_release!(_frontier_stored_2150, glam_args)
            _push_pull_cost_2153 = glam_release!(_push_pull_cost_2153, glam_args)
            _push_pull_cost_2154 = glam_release!(_push_pull_cost_2154, glam_args)
            if _push_pull_condition_2155[]
                _push_pull_condition_2155 = glam_release!(_push_pull_condition_2155, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_2149, 0), ))
                (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_e975d15947124ffa80a752ae1135cafe(frontier, _G_T_2149, remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_2149, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_2155 = glam_release!(_push_pull_condition_2155, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_b4d86d4e9fcd450085d2691fbb78e042(frontier, G, remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_2121 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_df06084eaf8a480987bde7b50d9dcb4b(remaining, degree, delta, k, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, remaining_count, _degree_2121, frontier, frontier_count, _condition_2129, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_2129[]
                _condition_2129 = glam_release!(_condition_2129, glam_args)
                _remaining_count_2120 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c0d41682b9f14bc28c462570dd9e143f(remaining_count, frontier_count, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, _remaining_count_2120)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_2140[]
                    if _remaining_in_dense_2132[]
                        _remaining_in_dense_2132 = glam_release!(_remaining_in_dense_2132, glam_args)
                        _remaining_nnz_2135 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_2133 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_2134 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_to_sparse_2134, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_86b28156827e4a1883033fa2bf04018b(remaining, _frontier_alt_2138, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, _remaining_alt_2130, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_2135, _remaining_use_dense_2133, _remaining_to_sparse_2134, finch_size(remaining, 0), finch_size(_frontier_alt_2138, 0))
                        _remaining_nnz_2135 = glam_release!(_remaining_nnz_2135, glam_args)
                        if _remaining_to_sparse_2134[]
                            _remaining_to_sparse_2134 = glam_release!(_remaining_to_sparse_2134, glam_args)
                            _remaining_alt_2130 = glam_release!(_remaining_alt_2130, glam_args)
                            _remaining_alt_2130 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_51bb9ac8a3c64ca790febb91ecd59b71(remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_2130, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_2134 = glam_release!(_remaining_to_sparse_2134, glam_args)
                        end
                    else
                        _remaining_in_dense_2132 = glam_release!(_remaining_in_dense_2132, glam_args)
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9f82f378dcff47dabd93abd8adf6979f(_remaining_alt_2130, _frontier_alt_2138, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_2138, 0))
                        _remaining_stored_2136 = glam_dimension_size(_remaining_alt_2130, 0)
                        _remaining_use_dense_2133 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_efbbf01de5b842aca89d3a980283376f(_remaining_stored_2136, _remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_2133)
                        _remaining_stored_2136 = glam_release!(_remaining_stored_2136, glam_args)
                        if _remaining_use_dense_2133[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_2130, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_776280c3602f49a5897a8b59d8748dbf(_remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_2130, 0))
                        end
                    end
                else
                    if _remaining_in_dense_2132[]
                        _remaining_in_dense_2132 = glam_release!(_remaining_in_dense_2132, glam_args)
                        _remaining_nnz_2135 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_2133 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_2134 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_to_sparse_2134, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_67ecd867af0c40038f04a09c24a75653(remaining, frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, G, decomp, degree, k, remaining_count, _remaining_nnz_2135, _remaining_use_dense_2133, _remaining_to_sparse_2134, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_2135 = glam_release!(_remaining_nnz_2135, glam_args)
                        if _remaining_to_sparse_2134[]
                            _remaining_to_sparse_2134 = glam_release!(_remaining_to_sparse_2134, glam_args)
                            _remaining_alt_2130 = glam_release!(_remaining_alt_2130, glam_args)
                            _remaining_alt_2130 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_51bb9ac8a3c64ca790febb91ecd59b71(remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_2130, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_2134 = glam_release!(_remaining_to_sparse_2134, glam_args)
                        end
                    else
                        _remaining_in_dense_2132 = glam_release!(_remaining_in_dense_2132, glam_args)
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9376cc651e3c477b94ddd42e4196ad97(_remaining_alt_2130, frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_2136 = glam_dimension_size(_remaining_alt_2130, 0)
                        _remaining_use_dense_2133 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_efbbf01de5b842aca89d3a980283376f(_remaining_stored_2136, _remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_2133)
                        _remaining_stored_2136 = glam_release!(_remaining_stored_2136, glam_args)
                        if _remaining_use_dense_2133[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_2130, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_776280c3602f49a5897a8b59d8748dbf(_remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_2130, 0))
                        end
                    end
                end
                _remaining_in_dense_2132 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, _remaining_use_dense_2133, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_17dffc19f84f4d7ab879e19163a2445d(_remaining_use_dense_2133, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_2132)
                if _remaining_use_dense_2133[]
                    _remaining_use_dense_2133 = glam_release!(_remaining_use_dense_2133, glam_args)
                    if _frontier_in_dense_2140[]
                        _push_pull_cost_2159 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_cost_2160 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_condition_2161 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _push_pull_condition_2161, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4e0bfcb5f0184e1b8020d7f734d1f1fc(_G_T_2149, remaining, _frontier_alt_2138, __G_T_2156_stored_2157, G, _G_stored_2152, __G_T_2149_stored_2151, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining_count, _push_pull_cost_2159, _push_pull_cost_2160, _push_pull_condition_2161)
                        _push_pull_cost_2159 = glam_release!(_push_pull_cost_2159, glam_args)
                        _push_pull_cost_2160 = glam_release!(_push_pull_cost_2160, glam_args)
                        if _push_pull_condition_2161[]
                            _push_pull_condition_2161 = glam_release!(_push_pull_condition_2161, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_2149, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_a93712f1b6604c58877803d81334a9e3(_frontier_alt_2138, _G_T_2149, remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_stored_2152, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_2138, 0), finch_size(_G_T_2149, 0))
                        else
                            _push_pull_condition_2161 = glam_release!(_push_pull_condition_2161, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_84850158a54d40a1b81234990be47d7f(_frontier_alt_2138, G, remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_2138, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_2163 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2166 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_cost_2167 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_condition_2168 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _push_pull_condition_2168, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_537badb4f64a46f7afc1c9ee6b06d665(_G_T_2149, remaining, _frontier_stored_2163, __G_T_2162_stored_2164, G, _G_stored_2152, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining_count, _push_pull_cost_2166, _push_pull_cost_2167, _push_pull_condition_2168)
                        _frontier_stored_2163 = glam_release!(_frontier_stored_2163, glam_args)
                        _push_pull_cost_2166 = glam_release!(_push_pull_cost_2166, glam_args)
                        _push_pull_cost_2167 = glam_release!(_push_pull_cost_2167, glam_args)
                        if _push_pull_condition_2168[]
                            _push_pull_condition_2168 = glam_release!(_push_pull_condition_2168, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_2149, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_26ac654bd77b4e46b2d8af5655b5df5c(frontier, _G_T_2149, remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_2149, 0))
                        else
                            _push_pull_condition_2168 = glam_release!(_push_pull_condition_2168, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_60e0a7253c504809b623bfe5e2f3b85c(frontier, G, remaining, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_2121 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _degree_2121, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b58fb7756f97410ba515b9e46eb378f7(remaining, degree, delta, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, frontier, k, remaining_count, _degree_2121, finch_size(remaining, 0), finch_size(_degree_2121, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_2140[]
                        _frontier_in_dense_2140 = glam_release!(_frontier_in_dense_2140, glam_args)
                        _frontier_alt_2138 = glam_release!(_frontier_alt_2138, glam_args)
                        _frontier_alt_2138 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_2143 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_2141 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_2142 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_to_sparse_2142, _frontier_use_dense_2141, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0721371c564d46cabb5685486fef6950(remaining, _degree_2121, k, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, remaining_count, _frontier_alt_2138, _frontier_nnz_2143, _frontier_use_dense_2141, _frontier_to_sparse_2142, finch_size(remaining, 0), finch_size(_frontier_alt_2138, 0))
                        _degree_2121 = glam_release!(_degree_2121, glam_args)
                        _frontier_nnz_2143 = glam_release!(_frontier_nnz_2143, glam_args)
                        if _frontier_to_sparse_2142[]
                            _frontier_to_sparse_2142 = glam_release!(_frontier_to_sparse_2142, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_2138, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_use_dense_2141, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2fa993501885478e945e343c011d567e(_frontier_alt_2138, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_use_dense_2141, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_2138, 0))
                        else
                            _frontier_to_sparse_2142 = glam_release!(_frontier_to_sparse_2142, glam_args)
                        end
                    else
                        _frontier_in_dense_2140 = glam_release!(_frontier_in_dense_2140, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9aee1fc28f314f53a094b4882c1703f4(remaining, _degree_2121, k, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_2121 = glam_release!(_degree_2121, glam_args)
                        _frontier_stored_2144 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_2141 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_use_dense_2141, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4424a4793e854803a5dcf1d6a1a37d8e(_frontier_stored_2144, frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_2141)
                        _frontier_stored_2144 = glam_release!(_frontier_stored_2144, glam_args)
                        if _frontier_use_dense_2141[]
                            _frontier_alt_2138 = glam_release!(_frontier_alt_2138, glam_args)
                            _frontier_alt_2138 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_use_dense_2141, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0bf85b4553a54491839b6d5af78af0b0(frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_use_dense_2141, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_2138, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_2140 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6ebc06229fae4172ad0f7f1c6dd4f240(_frontier_use_dense_2141, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_2140)
                    _frontier_use_dense_2141 = glam_release!(_frontier_use_dense_2141, glam_args)
                else
                    _remaining_use_dense_2133 = glam_release!(_remaining_use_dense_2133, glam_args)
                    if _frontier_in_dense_2140[]
                        __remaining_alt_2130_stored_2170 = glam_dimension_size(_remaining_alt_2130, 0)
                        _push_pull_cost_2173 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_cost_2174 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_condition_2175 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _push_pull_condition_2175, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6a46d9449d43479eab2ee98d9894ec3f(_G_T_2149, __remaining_alt_2130_stored_2170, _frontier_alt_2138, __G_T_2169_stored_2171, G, _G_stored_2152, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2176_stored_2179, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_2173, _push_pull_cost_2174, _push_pull_condition_2175)
                        __remaining_alt_2130_stored_2170 = glam_release!(__remaining_alt_2130_stored_2170, glam_args)
                        _push_pull_cost_2173 = glam_release!(_push_pull_cost_2173, glam_args)
                        _push_pull_cost_2174 = glam_release!(_push_pull_cost_2174, glam_args)
                        if _push_pull_condition_2175[]
                            _push_pull_condition_2175 = glam_release!(_push_pull_condition_2175, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_2149, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_356eb7bd960f4b6fa8a40954e924697f(_frontier_alt_2138, _G_T_2149, _remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_stored_2152, _frontier_in_dense_2140, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_2138, 0), finch_size(_G_T_2149, 0))
                        else
                            _push_pull_condition_2175 = glam_release!(_push_pull_condition_2175, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ee11b57c93d9457594ebe0d27d51ceea(_frontier_alt_2138, G, _remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_2138, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_2130_stored_2177 = glam_dimension_size(_remaining_alt_2130, 0)
                        _frontier_stored_2178 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_2181 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_cost_2182 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
                        _push_pull_condition_2183 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _push_pull_condition_2183, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_691215ec8d7b49e9885e9d5d2df859cf(_G_T_2149, __remaining_alt_2130_stored_2177, _frontier_stored_2178, __G_T_2176_stored_2179, G, _G_stored_2152, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_2181, _push_pull_cost_2182, _push_pull_condition_2183)
                        __remaining_alt_2130_stored_2177 = glam_release!(__remaining_alt_2130_stored_2177, glam_args)
                        _frontier_stored_2178 = glam_release!(_frontier_stored_2178, glam_args)
                        _push_pull_cost_2181 = glam_release!(_push_pull_cost_2181, glam_args)
                        _push_pull_cost_2182 = glam_release!(_push_pull_cost_2182, glam_args)
                        if _push_pull_condition_2183[]
                            _push_pull_condition_2183 = glam_release!(_push_pull_condition_2183, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_2149, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_c14ed5208e5041f5abd2d8aeee8cd3d5(frontier, _G_T_2149, _remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_2149, 0))
                        else
                            _push_pull_condition_2183 = glam_release!(_push_pull_condition_2183, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_2debebccd6544d41814a3564f28f7165(frontier, G, _remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_in_dense_2132, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_2121 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_2130, 0), ))
                    (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _degree_2121, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5e671aef8e5f496ea3eeb17f97147d74(_remaining_alt_2130, degree, delta, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_in_dense_2132, G, decomp, frontier, k, remaining, remaining_count, _degree_2121, finch_size(_remaining_alt_2130, 0), finch_size(_degree_2121, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_2140[]
                        _frontier_in_dense_2140 = glam_release!(_frontier_in_dense_2140, glam_args)
                        _frontier_alt_2138 = glam_release!(_frontier_alt_2138, glam_args)
                        _frontier_alt_2138 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_2130, 0), ))
                        _frontier_nnz_2147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_2145 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_2146 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_to_sparse_2146, _frontier_use_dense_2145, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e6cbd2167ffc4c82bdfa5a8aa2550466(_remaining_alt_2130, _degree_2121, k, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _remaining_in_dense_2132, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_2138, _frontier_nnz_2147, _frontier_use_dense_2145, _frontier_to_sparse_2146, finch_size(_remaining_alt_2130, 0), finch_size(_frontier_alt_2138, 0))
                        _degree_2121 = glam_release!(_degree_2121, glam_args)
                        _frontier_nnz_2147 = glam_release!(_frontier_nnz_2147, glam_args)
                        if _frontier_to_sparse_2146[]
                            _frontier_to_sparse_2146 = glam_release!(_frontier_to_sparse_2146, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_2138, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_use_dense_2145, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2fa993501885478e945e343c011d567e(_frontier_alt_2138, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_use_dense_2145, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_2138, 0))
                        else
                            _frontier_to_sparse_2146 = glam_release!(_frontier_to_sparse_2146, glam_args)
                        end
                    else
                        _frontier_in_dense_2140 = glam_release!(_frontier_in_dense_2140, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_remaining_alt_2130, 0), ))
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f6c9f18bb16e4524b8610f58ef3998b2(_remaining_alt_2130, _degree_2121, k, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_in_dense_2132, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_2130, 0))
                        _degree_2121 = glam_release!(_degree_2121, glam_args)
                        _frontier_stored_2148 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_2145 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_use_dense_2145, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4424a4793e854803a5dcf1d6a1a37d8e(_frontier_stored_2148, frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_2145)
                        _frontier_stored_2148 = glam_release!(_frontier_stored_2148, glam_args)
                        if _frontier_use_dense_2145[]
                            _frontier_alt_2138 = glam_release!(_frontier_alt_2138, glam_args)
                            _frontier_alt_2138 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_use_dense_2145, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0bf85b4553a54491839b6d5af78af0b0(frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_use_dense_2145, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_2138, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_2140 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6ebc06229fae4172ad0f7f1c6dd4f240(_frontier_use_dense_2145, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_2140)
                    _frontier_use_dense_2145 = glam_release!(_frontier_use_dense_2145, glam_args)
                end
                if _frontier_in_dense_2140[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_5f66ccb61a4f429b8b8933e59250f260(_frontier_alt_2138, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_2138, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_8d92edfa548d4a42865ed4823dc20be0(frontier, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_2129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2129, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_675d9f8349f24ef5b36424bec555562a(frontier_count, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_alt_2138, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_dense_2132, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_2129)
            end
            _condition_2129 = glam_release!(_condition_2129, glam_args)
            break
        end
        _condition_2129 = glam_release!(_condition_2129, glam_args)
        _remaining_in_alt_2137 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, _remaining_alt_2130, _remaining_in_alt_2137, G, decomp, degree, k, remaining, remaining_count, ) = kernel_0192eb4fcf5f439ab69c5e96fd4a880c(_remaining_in_dense_2132, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, _remaining_alt_2130, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_2137)
        _frontier_alt_2138 = glam_release!(_frontier_alt_2138, glam_args)
        _remaining_in_dense_2132 = glam_release!(_remaining_in_dense_2132, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_2137[]
            _remaining_in_alt_2137 = glam_release!(_remaining_in_alt_2137, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_2130, 0), ))
            (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, G, decomp, degree, k, remaining, remaining_count, ) = kernel_0818fdc2fea14acabe0ced3855cae772(_remaining_alt_2130, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _frontier_in_dense_2140, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_2130, 0))
            _remaining_alt_2130 = glam_release!(_remaining_alt_2130, glam_args)
        else
            _remaining_in_alt_2137 = glam_release!(_remaining_in_alt_2137, glam_args)
            _remaining_alt_2130 = glam_release!(_remaining_alt_2130, glam_args)
        end
        if _frontier_in_dense_2140[]
            _frontier_in_dense_2140 = glam_release!(_frontier_in_dense_2140, glam_args)
        else
            _frontier_in_dense_2140 = glam_release!(_frontier_in_dense_2140, glam_args)
        end
        _condition_2128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, _condition_2128, G, decomp, degree, k, remaining, remaining_count, ) = kernel_bbe8c5291a1441fd993e84384949d8dd(remaining_count, __G_T_2149_stored_2151, __G_T_2156_stored_2157, __G_T_2162_stored_2164, __G_T_2169_stored_2171, __G_T_2176_stored_2179, _G_T_2149, _G_stored_2152, G, decomp, degree, k, remaining, _condition_2128)
    end
    _condition_2128 = glam_release!(_condition_2128, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore_all(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
