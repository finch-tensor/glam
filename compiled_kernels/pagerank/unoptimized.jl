module Glam_pagerank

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), itermax :: FiberTensorFType(ElementLevelFType(fv=0)), tol :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#154 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#154, G, damping, itermax, tol
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_be548c05bab341059029b7a8a3df97cc(v0,v1,v2,v3,v4)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), r :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), itermax :: FiberTensorFType(ElementLevelFType(fv=0)), tol :: FiberTensorFType(ElementLevelFType(fv=0.0)), deg :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), d :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #r#151 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rdiff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iters :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#159, G, d, itermax, iters, r, teleport, tol
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_3eb8835f95964235b89a0c538a1019c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v5 .= 0
        for v18 = 1:v12
            for v19 = 1:v13
                v5[v18] += v0[v19,v18]
            end
        end
        v6 .= 0.0
        for v20 = 1:v15
            v6[v20] <<Finch.initwrite(0.0)>>= (max(v5[v20],1) / v1[])
        end
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= ((1.0 - v1[]) / finch_size(v0,0))
        v2 .= 0.0
        for v21 = 1:v14
            v2[v21] <<Finch.initwrite(0.0)>>= 1.0
        end
        v8 .= 0.0
        for v22 = 1:v14
            v8[v22] <<Finch.initwrite(0.0)>>= (v2[v22] / finch_size(v0,0))
        end
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= 1.0
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= 0
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= Finch.and((v10[] < v3[]),(v9[] > v4[]))
        return v11,v0,v6,v3,v10,v8,v7,v4
    end
end)

# block kernel 2
# arguments: r :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), d :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), iters :: FiberTensorFType(ElementLevelFType(fv=0)), itermax :: FiberTensorFType(ElementLevelFType(fv=0)), tol :: FiberTensorFType(ElementLevelFType(fv=0.0)), w :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), t :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), r_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rdiff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#159 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#159, G, d, itermax, iters, r, teleport, tol
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_5d600876bfa1402db5dfcd670a090c52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v17)
        v7 .= 0.0
        for v19 = 1:v12
            v7[v19] <<Finch.initwrite(0.0)>>= (v0[v19] / v1[v19])
        end
        v8 .= 0.0
        for v20 = 1:v14
            if !isequal(v7[v20],0.0)
                for v21 = 1:v15
                    v8[v21] += (v2[v21,v20] * v7[v20])
                end
            end
        end
        v9 .= 0.0
        for v22 = 1:v17
            v9[v22] <<Finch.initwrite(0.0)>>= (v8[v22] + v3[])
        end
        v10 .= 0.0
        for v23 = 1:v12
            v10[] += max((v0[v23] - v9[v23]),(v9[v23] - v0[v23]))
        end
        v4[] += 1
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= Finch.and((v4[] < v5[]),(v10[] > v6[]))
        return v11,v2,v1,v5,v4,v9,v3,v6
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function pagerank(G, damping, tol, itermax)
    local _init_arg_154, r, deg, d, teleport, _r_151, rdiff, iters, _condition_159, w, t, r_new
    glam_args = (G, damping, tol, itermax, )
    _init_arg_154 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_154, G, damping, itermax, tol, ) = kernel_be548c05bab341059029b7a8a3df97cc(G, damping, itermax, tol, _init_arg_154)
    r = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_154[]))), Int(_init_arg_154[])))
    _init_arg_154 = glam_release!(_init_arg_154, glam_args)
    deg = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    d = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    _r_151 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(r, 0), ))
    rdiff = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    iters = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_159 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
    glam_release!(r, glam_args)
    (_condition_159, G, d, itermax, iters, r, teleport, tol, ) = kernel_3eb8835f95964235b89a0c538a1019c7(G, damping, r, itermax, tol, deg, d, teleport, _r_151, rdiff, iters, _condition_159, finch_size(G, 0), finch_size(G, 1), finch_size(r, 0), finch_size(deg, 0))
    deg = glam_release!(deg, glam_args)
    rdiff = glam_release!(rdiff, glam_args)
    while _condition_159[]
        _condition_159 = glam_release!(_condition_159, glam_args)
        w = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(r, 0), ))
        t = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(r, 0), ))
        r_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(r, 0), ))
        rdiff = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _condition_159 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        glam_release!(r, glam_args)
        (_condition_159, G, d, itermax, iters, r, teleport, tol, ) = kernel_5d600876bfa1402db5dfcd670a090c52(r, d, G, teleport, iters, itermax, tol, w, t, r_new, rdiff, _condition_159, finch_size(r, 0), finch_size(G, 0), finch_size(G, 1), finch_size(t, 0))
        rdiff = glam_release!(rdiff, glam_args)
        t = glam_release!(t, glam_args)
        w = glam_release!(w, glam_args)
    end
    _condition_159 = glam_release!(_condition_159, glam_args)
    return (r, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = pagerank(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
