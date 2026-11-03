module Glam_bellman_ford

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#0, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0f70cd48c1f2457f8d56a143ca61d4e2(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_021d6aaa6abb4532ad9ef30a65bdaeb9(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#23 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#23, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_fdda139ea35c47608f7d4e697240b76d(v0,v1,v2,v3,v4,v5)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v0,v2,v3,v1,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#21 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#21, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_330b3126a54e4c7ba3c39420e152ff7e(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v5,v0,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#3 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#5, #condition#3, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4bedf507216a4eac8401d5e8e12e4790(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v13)
        v5 .= Inf
        for v14 = 1:v8
            v5[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        v6 .= Inf
        for v15 = 1:v8
            if !isequal(v0[v15],Inf)
                for v16 = 1:v10
                    v6[v16] <<min>>= (v0[v15] + v1[v16,v15])
                end
            end
        end
        for v17 = 1:v13
            v0[v17] <<min>>= v6[v17]
        end
        v2[] += 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v2[] > finch_size(v1,0))
        return v5,v7,v0,v1,v3,v4,v2
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_1aff50eab4e84487ad61d6f13c37ce84(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 6
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#5, #init_arg#16, #init_arg#17, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_681dcd62c2eb4eb3a30bde90ad26eae2(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v6,v7,v2,v0,v3,v4,v5
    end
end)

# block kernel 7
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#8_staged#140 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#5, #G_T#8, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c23cfcd51f574987a8651fe09ff936cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15,v16)
        v7 .= Inf
        for v17 = 1:v8
            for v18 = 1:v9
                if !isequal(v0[v18,v17],Inf)
                    v7[v17,v18] <<Finch.initwrite(Inf)>>= v0[v18,v17]
                end
            end
        end
        v6 .= Inf
        for v19 = 1:v15
            for v20 = 1:v16
                if !isequal(v7[v20,v19],Inf)
                    v6[v20,v19] <<Finch.initwrite(Inf)>>= v7[v20,v19]
                end
            end
        end
        return v1,v6,v2,v0,v3,v4,v5
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#8_stored#10, #D_prev#5, #G_T#8, #G_stored#11, #init_arg#20, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_73834a166e5442039e7e9e769dea852e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v9,v0,v5,v6,v7,v8
    end
end)

# block kernel 9
# arguments: ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8_stored#10, #D_prev#5, #G_T#8, #G_stored#11, #changed#18, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6d32d37f647c4abcb047dfe5ffd0d07e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v9,v4,v5,v6,v7,v8
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#8_stored#10, #D_prev#19, #D_prev#5, #G_T#8, #G_stored#11, #active#6, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
        v12 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_3359d605501345dca1e15a13750e8cc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v19)
        v9 .= Inf
        for v20 = 1:v11
            v9[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        v10 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v1[v21],v0[v21]),v0[v21],Inf),Inf)
                v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v21],v0[v21]),v0[v21],Inf)
            end
        end
        for v22 = 1:v19
            if !isequal(v10[v22],Inf)
                v1[v22] := v0[v22]
            end
        end
        return v2,v9,v1,v3,v4,v10,v0,v5,v6,v7,v8
    end
end)

# block kernel 11
# arguments: #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#6_stored#9 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#12 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#13 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8_stored#10, #D_prev#19, #D_prev#5, #G_T#8, #G_stored#11, #active#6, #push_pull_condition#14, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eb7dbcca6e834de8bc17a9a06b517924(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v5,v6,v0,v4,v7,v14,v8,v3,v9,v10,v11
    end
end)

# block kernel 12
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#297 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#8_stored#10, #D_prev#19, #D_prev#5, #G_T#8, #G_stored#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_f2d06510d5694d4e821010027938292c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v23 = 1:v14
            v12 .= Inf
            for v24 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v24)] + v1[v24,v23])
            end
            v11[v23] <<min>>= v12[]
        end
        return v2,v3,v4,v1,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: #active#6 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#8_stored#10, #D_prev#19, #D_prev#5, #G_T#8, #G_stored#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_6cc08f2112ae40bfbb8243bf105e28a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                for v23 = 1:v14
                    v11[v23] <<min>>= (v0[v22] + v1[v23,v22])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v11,v1,v8,v9,v10
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#3 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8_stored#10, #D_prev#19, #D_prev#5, #G_T#8, #G_stored#11, #condition#3, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
    Finch.@finch_kernel function kernel_1ab9aa485c174a4cab3f1942aa075c06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        for v21 = 1:v13
            v0[v21] <<min>>= v1[v21]
        end
        v2[] += 1
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v2[] > finch_size(v3,0))
        return v4,v5,v6,v7,v8,v11,v0,v3,v9,v10,v2
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
# reuses kernel_1aff50eab4e84487ad61d6f13c37ce84

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#19 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#8_stored#10 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#5 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#8 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#8_stored#10, #D_prev#5, #G_T#8, #G_stored#11, #changed#18, D, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
    Finch.@finch_kernel function kernel_0757d04c7f5648a4ad84ee3a30488742(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[] |= !isequal(v0[v19],v1[v19])
        end
        return v2,v3,v4,v5,v10,v0,v6,v7,v8,v9
    end
end)

# block kernel 17
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, D, G, source
# reuses kernel_021d6aaa6abb4532ad9ef30a65bdaeb9

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#444 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), Tuple{Float64, Int64}[]), 1))
        v6 = 1
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_3c43c80431634c33b8f5b158f1a57fe0(v0,v1,v2,v3,v4,v5,v6,v8,v12)
        v5 .= (Inf, -1)
        for v13 = 1:v6
            for v14 = 1:v8
                v5[v14] <<Finch.minby>>= ((v0[v13] + ifelse(v1[v14,v13],Inf,v2[v14,v13])), (v13 - 1))
            end
        end
        v4 .= -1
        for v15 = 1:v12
            v4[v15] <<Finch.initwrite(-1)>>= last(v5[v15])
        end
        v4[identity(v3[] + 1)] := -1
        return v0,v4
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7()))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))

function bellman_ford(G, source)
    local _init_arg_0, D, _init_arg_1, P, t, _init_arg_23, _changed_21, _D_prev_5, D_new, _condition_3, __G_T_8_found_15, _G_T_8, _init_arg_16, _init_arg_17, __G_T_8_staged_140, _G_stored_11, __G_T_8_stored_10, _init_arg_20, _changed_18, _D_prev_19, _active_6, __active_6_stored_9, _push_pull_cost_12, _push_pull_cost_13, _push_pull_condition_14, _short_circuit_297, _init_arg_4, I, _P_argmin_444
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_0f70cd48c1f2457f8d56a143ca61d4e2(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, D, G, source, ) = kernel_021d6aaa6abb4532ad9ef30a65bdaeb9(G, D, source, _init_arg_1)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_23 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_23, D, G, P, source, t, ) = kernel_fdda139ea35c47608f7d4e697240b76d(D, source, G, P, t, _init_arg_23)
    _init_arg_23 = glam_release!(_init_arg_23, glam_args)
    _changed_21 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_21, D, G, P, source, t, ) = kernel_330b3126a54e4c7ba3c39420e152ff7e(D, G, P, source, t, _changed_21)
    while _changed_21[]
        _changed_21 = glam_release!(_changed_21, glam_args)
        _D_prev_5 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _condition_3 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_5, _condition_3, D, G, P, source, t, ) = kernel_4bedf507216a4eac8401d5e8e12e4790(D, G, t, P, source, _D_prev_5, D_new, _condition_3, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        D_new = glam_release!(D_new, glam_args)
        if _condition_3[]
            _condition_3 = glam_release!(_condition_3, glam_args)
            (D, P, ) = kernel_1aff50eab4e84487ad61d6f13c37ce84(D, P, finch_size(D, 0))
            _D_prev_5 = glam_release!(_D_prev_5, glam_args)
            t = glam_release!(t, glam_args)
            return (D, P, )
        else
            _condition_3 = glam_release!(_condition_3, glam_args)
        end
        __G_T_8_found_15 = glam_has_transpose(G, (1, 0,))
        if __G_T_8_found_15[]
            __G_T_8_found_15 = glam_release!(__G_T_8_found_15, glam_args)
            _G_T_8 = glam_transpose(G, (1, 0,))
        else
            __G_T_8_found_15 = glam_release!(__G_T_8_found_15, glam_args)
            _init_arg_16 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_5, _init_arg_16, _init_arg_17, D, G, P, source, t, ) = kernel_681dcd62c2eb4eb3a30bde90ad26eae2(G, _D_prev_5, D, P, source, t, _init_arg_16, _init_arg_17)
            _init_arg_16 = glam_release!(_init_arg_16, glam_args)
            _init_arg_17 = glam_release!(_init_arg_17, glam_args)
            _G_T_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), finch_size(G, 0), ))
            __G_T_8_staged_140 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
            (_D_prev_5, _G_T_8, D, G, P, source, t, ) = kernel_c23cfcd51f574987a8651fe09ff936cf(G, _D_prev_5, D, P, source, t, _G_T_8, __G_T_8_staged_140, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_8_staged_140, 0), finch_size(__G_T_8_staged_140, 1))
            __G_T_8_staged_140 = glam_release!(__G_T_8_staged_140, glam_args)
        end
        _G_stored_11 = glam_dimension_size(G, 1)
        __G_T_8_stored_10 = glam_dimension_size(_G_T_8, 1)
        _init_arg_20 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_8_stored_10, _D_prev_5, _G_T_8, _G_stored_11, _init_arg_20, D, G, P, source, t, ) = kernel_73834a166e5442039e7e9e769dea852e(D, __G_T_8_stored_10, _D_prev_5, _G_T_8, _G_stored_11, G, P, source, t, _init_arg_20)
        _init_arg_20 = glam_release!(_init_arg_20, glam_args)
        _changed_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_8_stored_10, _D_prev_5, _G_T_8, _G_stored_11, _changed_18, D, G, P, source, t, ) = kernel_6d32d37f647c4abcb047dfe5ffd0d07e(__G_T_8_stored_10, _D_prev_5, _G_T_8, _G_stored_11, D, G, P, source, t, _changed_18)
        while _changed_18[]
            _changed_18 = glam_release!(_changed_18, glam_args)
            _D_prev_19 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
            _active_6 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            (__G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, _active_6, D, G, P, source, t, ) = kernel_3359d605501345dca1e15a13750e8cc1(D, _D_prev_5, __G_T_8_stored_10, _G_T_8, _G_stored_11, G, P, source, t, _D_prev_19, _active_6, finch_size(D, 0), finch_size(_D_prev_5, 0), finch_size(_active_6, 0))
            __active_6_stored_9 = glam_dimension_size(_active_6, 0)
            _push_pull_cost_12 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
            _push_pull_cost_13 = glam_acquire(glam_alloc_7, GLAM_POOL_7, ())
            _push_pull_condition_14 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, _active_6, _push_pull_condition_14, D, G, P, source, t, ) = kernel_eb7dbcca6e834de8bc17a9a06b517924(_G_T_8, __active_6_stored_9, __G_T_8_stored_10, G, _G_stored_11, _D_prev_19, _D_prev_5, _active_6, D, P, source, t, _push_pull_cost_12, _push_pull_cost_13, _push_pull_condition_14)
            __active_6_stored_9 = glam_release!(__active_6_stored_9, glam_args)
            _push_pull_cost_12 = glam_release!(_push_pull_cost_12, glam_args)
            _push_pull_cost_13 = glam_release!(_push_pull_cost_13, glam_args)
            if _push_pull_condition_14[]
                _push_pull_condition_14 = glam_release!(_push_pull_condition_14, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_8, 0), ))
                _short_circuit_297 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, D, D_new, G, P, source, t, ) = kernel_f2d06510d5694d4e821010027938292c(_active_6, _G_T_8, __G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_stored_11, D, G, P, source, t, D_new, _short_circuit_297, finch_size(_active_6, 0), finch_size(_G_T_8, 0))
                _active_6 = glam_release!(_active_6, glam_args)
                _short_circuit_297 = glam_release!(_short_circuit_297, glam_args)
            else
                _push_pull_condition_14 = glam_release!(_push_pull_condition_14, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                (__G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, D, D_new, G, P, source, t, ) = kernel_6cc08f2112ae40bfbb8243bf105e28a2(_active_6, G, __G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, D, P, source, t, D_new, finch_size(_active_6, 0), finch_size(G, 1))
                _active_6 = glam_release!(_active_6, glam_args)
            end
            _condition_3 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, _condition_3, D, G, P, source, t, ) = kernel_1ab9aa485c174a4cab3f1942aa075c06(D, D_new, t, G, __G_T_8_stored_10, _D_prev_19, _D_prev_5, _G_T_8, _G_stored_11, P, source, _condition_3, finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            if _condition_3[]
                _condition_3 = glam_release!(_condition_3, glam_args)
                (D, P, ) = kernel_1aff50eab4e84487ad61d6f13c37ce84(D, P, finch_size(D, 0))
                __G_T_8_stored_10 = glam_release!(__G_T_8_stored_10, glam_args)
                _D_prev_19 = glam_release!(_D_prev_19, glam_args)
                _D_prev_5 = glam_release!(_D_prev_5, glam_args)
                _G_T_8 = glam_release!(_G_T_8, glam_args)
                _G_stored_11 = glam_release!(_G_stored_11, glam_args)
                t = glam_release!(t, glam_args)
                return (D, P, )
            else
                _condition_3 = glam_release!(_condition_3, glam_args)
            end
            _changed_18 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_8_stored_10, _D_prev_5, _G_T_8, _G_stored_11, _changed_18, D, G, P, source, t, ) = kernel_0757d04c7f5648a4ad84ee3a30488742(D, _D_prev_19, __G_T_8_stored_10, _D_prev_5, _G_T_8, _G_stored_11, G, P, source, t, _changed_18, finch_size(D, 0))
            _D_prev_19 = glam_release!(_D_prev_19, glam_args)
        end
        _changed_18 = glam_release!(_changed_18, glam_args)
        break
    end
    _changed_21 = glam_release!(_changed_21, glam_args)
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, D, G, source, ) = kernel_021d6aaa6abb4532ad9ef30a65bdaeb9(G, D, source, _init_arg_4)
    P = glam_release!(P, glam_args)
    t = glam_release!(t, glam_args)
    I = glam_diagonal(_init_arg_4)
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    P = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(I, 1), ))
    _P_argmin_444 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(I, 1), ))
    (D, P, ) = kernel_3c43c80431634c33b8f5b158f1a57fe0(D, I, G, source, P, _P_argmin_444, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_444, 0))
    _P_argmin_444 = glam_release!(_P_argmin_444, glam_args)
    I = glam_release!(I, glam_args)
    return (D, P, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bellman_ford(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
