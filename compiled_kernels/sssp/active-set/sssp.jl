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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14569 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14569, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_945eb76e515646e6917034b19f426cc2(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14581 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#14581, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e692011a723e42549462e96471eeb699(v0,v1,v2,v3)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#14571 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14574 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#14571, #changed#14574, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_cbe66d6c6ffc450593ac3cdf44662131(v0,v1,v2,v3,v4,v5,v7,v9)
        v2 .= Inf
        for v10 = 1:v5
            v2[v10] <<Finch.initwrite(Inf)>>= v0[v10]
        end
        v3 .= Inf
        for v11 = 1:v5
            if !isequal(v0[v11],Inf)
                for v12 = 1:v7
                    v3[v12] <<min>>= (v0[v11] + v1[v12,v11])
                end
            end
        end
        for v13 = 1:v9
            v0[v13] <<min>>= v3[v13]
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v2,v4,v0,v1
    end
end)

# block kernel 3
# arguments: #D_prev#14571 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#14571_prev#14575 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#14572 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#14571_changed#14577 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#14580 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#14574 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#14571, #changed#14574, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v12 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_69c44ff891f0497493f2d3047131970d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v14,v15)
        v3 .= Inf
        for v16 = 1:v9
            v3[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v4 .= Inf
        for v17 = 1:v9
            if !isequal(ifelse(!isequal(v0[v17],v1[v17]),v1[v17],Inf),Inf)
                v4[v17] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v17],v1[v17]),v1[v17],Inf)
            end
        end
        for v18 = 1:v14
            if !isequal(v4[v18],Inf)
                v0[v18] := v1[v18]
            end
        end
        v5 .= Inf
        for v19 = 1:v14
            if !isequal(v4[v19],Inf)
                for v20 = 1:v12
                    v5[v20] <<min>>= (v4[v19] + v2[v20,v19])
                end
            end
        end
        for v21 = 1:v15
            v1[v21] <<min>>= v5[v21]
        end
        v6 .= false
        for v22 = 1:v9
            v6[] |= !isequal(v0[v22],v3[v22])
        end
        v7 .= false
        for v23 = 1:v10
            v7[] |= !isequal(v1[v23],v0[v23])
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= Finch.or(v6[],v7[])
        return v0,v8,v1,v2
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function sssp(G, source)
    local _init_arg_14569, D, _changed_14581, _D_prev_14571, D_new, _changed_14574, __D_prev_14571_prev_14575, _active_14572, __D_prev_14571_changed_14577, _D_changed_14580
    glam_args = (G, source, )
    _init_arg_14569 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14569, G, source, ) = kernel_945eb76e515646e6917034b19f426cc2(G, source, _init_arg_14569)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14569[]))), Int(_init_arg_14569[])))
    _init_arg_14569 = glam_release!(_init_arg_14569, glam_args)
    _changed_14581 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_14581, D, G, ) = kernel_e692011a723e42549462e96471eeb699(D, source, G, _changed_14581)
    while _changed_14581[]
        _changed_14581 = glam_release!(_changed_14581, glam_args)
        _D_prev_14571 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _changed_14574 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_14571, _changed_14574, D, G, ) = kernel_cbe66d6c6ffc450593ac3cdf44662131(D, G, _D_prev_14571, D_new, _changed_14574, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        D_new = glam_release!(D_new, glam_args)
        while _changed_14574[]
            _changed_14574 = glam_release!(_changed_14574, glam_args)
            __D_prev_14571_prev_14575 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_14571, 0), ))
            _active_14572 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_14571, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_14571, 0), ))
            __D_prev_14571_changed_14577 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_changed_14580 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_14574 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_14571, _changed_14574, D, G, ) = kernel_69c44ff891f0497493f2d3047131970d(_D_prev_14571, D, G, __D_prev_14571_prev_14575, _active_14572, D_new, __D_prev_14571_changed_14577, _D_changed_14580, _changed_14574, finch_size(_D_prev_14571, 0), finch_size(D, 0), finch_size(G, 1), finch_size(_active_14572, 0), finch_size(D_new, 0))
            __D_prev_14571_changed_14577 = glam_release!(__D_prev_14571_changed_14577, glam_args)
            __D_prev_14571_prev_14575 = glam_release!(__D_prev_14571_prev_14575, glam_args)
            _D_changed_14580 = glam_release!(_D_changed_14580, glam_args)
            _active_14572 = glam_release!(_active_14572, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_14574 = glam_release!(_changed_14574, glam_args)
        break
    end
    _changed_14581 = glam_release!(_changed_14581, glam_args)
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
