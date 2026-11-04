module Glam_kcore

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#86 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#86, G, degree, frontier, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_347fd5431c7e44dead9ce9be8ad49d08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v2 .= 0
        for v12 = 1:v7
            for v13 = 1:v8
                v2[v12] += v0[v13,v12]
            end
        end
        v3 .= false
        for v14 = 1:v9
            v3[v14] <<Finch.initwrite(false)>>= (v2[v14] > 0)
        end
        v4 .= false
        for v15 = 1:v10
            if !isequal(Finch.and(v3[v15],(v2[v15] < v1[])),false)
                v4[v15] <<Finch.initwrite(false)>>= Finch.and(v3[v15],(v2[v15] < v1[]))
            end
        end
        v5 .= 0
        for v16 = 1:v11
            v5[] += v4[v16]
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v6,v0,v2,v4,v1,v3
    end
end)

# block kernel 1
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #degree#79 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#86 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#86, G, degree, frontier, k, remaining
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_2a910a684c1f4396842e60486de0e6c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        for v16 = 1:v10
            v0[v16] &= !(v1[v16])
        end
        v5 .= 0
        for v17 = 1:v10
            if !isequal(v1[v17],false)
                for v18 = 1:v12
                    v5[v18] += Finch.and(v1[v17],v2[v18,v17])
                end
            end
        end
        v6 .= 0
        for v19 = 1:v9
            v6[v19] <<Finch.initwrite(0)>>= ifelse(v0[v19],(v3[v19] - v5[v19]),0)
        end
        v1 .= false
        for v20 = 1:v9
            if !isequal(Finch.and(v0[v20],(v6[v20] < v4[])),false)
                v1[v20] <<Finch.initwrite(false)>>= Finch.and(v0[v20],(v6[v20] < v4[]))
            end
        end
        v7 .= 0
        for v21 = 1:v10
            v7[] += v1[v21]
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v8,v2,v6,v1,v4,v0
    end
end)

# block kernel 2
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), decomp :: FiberTensorFType(SparseListLevelFType(ElementLevelFType(fv=-1)))
# produces: decomp
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(-1, Int64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])))
        v3 = 1
    Finch.@finch_kernel function kernel_e4d35c412b9b489aa3a9b2224a3a6b35(v0,v1,v2,v3)
        v2 .= -1
        for v5 = 1:v3
            if !isequal(ifelse(v0[v5],v1[],-1),-1)
                v2[v5] <<Finch.initwrite(-1)>>= ifelse(v0[v5],v1[],-1)
            end
        end
        return v2
    end
end)

glam_alloc_1(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1)))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseListLevel(Finch.ElementLevel(-1, fill(Int64(-1), 0)), d1, Finch.PlusOneVector(zeros(Int64, 2)), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function kcore(G, k)
    local degree, remaining, frontier, frontier_count, _condition_86, delta, _degree_79, decomp
    glam_args = (G, k, )
    degree = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    frontier = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    frontier_count = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    _condition_86 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
    (_condition_86, G, degree, frontier, k, remaining, ) = kernel_347fd5431c7e44dead9ce9be8ad49d08(G, k, degree, remaining, frontier, frontier_count, _condition_86, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
    frontier_count = glam_release!(frontier_count, glam_args)
    while _condition_86[]
        _condition_86 = glam_release!(_condition_86, glam_args)
        delta = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(remaining, 0), ))
        _degree_79 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(remaining, 0), ))
        frontier_count = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _condition_86 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        glam_release!(degree, glam_args)
        (_condition_86, G, degree, frontier, k, remaining, ) = kernel_2a910a684c1f4396842e60486de0e6c8(remaining, frontier, G, degree, k, delta, _degree_79, frontier_count, _condition_86, finch_size(remaining, 0), finch_size(frontier, 0), finch_size(G, 1))
        delta = glam_release!(delta, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
    end
    _condition_86 = glam_release!(_condition_86, glam_args)
    decomp = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(remaining, 0), ))
    (decomp, ) = kernel_e4d35c412b9b489aa3a9b2224a3a6b35(remaining, k, decomp, finch_size(remaining, 0))
    degree = glam_release!(degree, glam_args)
    frontier = glam_release!(frontier, glam_args)
    remaining = glam_release!(remaining, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
