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

# block kernel 0
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18119, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_69d0be2124ee4318b600645eb49a9435(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        for v10 = 1:v4
            for v11 = 1:v5
                v2[v11,v10] <<Finch.initwrite(Inf)>>= ifelse(v0[v11,v10],0.0,Inf)
            end
        end
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#18106, #changed#18110, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v6 = 1
        v8 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_21266acaad2e4e5ea2c6f1de17da3ac3(v0,v1,v2,v3,v4,v5,v6,v8,v11,v12)
        v2 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                v2[v14,v13] <<Finch.initwrite(Inf)>>= v0[v14,v13]
            end
        end
        v3 .= Inf
        for v15 = 1:v5
            for v16 = 1:v6
                if !isequal(v0[v16,v15],Inf)
                    for v17 = 1:v8
                        v3[v17,v15] <<min>>= (v0[v16,v15] + v1[v17,v16])
                    end
                end
            end
        end
        for v18 = 1:v11
            for v19 = 1:v12
                v0[v19,v18] <<min>>= v3[v19,v18]
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        return v2,v4,v0,v1
    end
end)

# block kernel 2
# arguments: #D_prev#18106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18106_prev#18111 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18107 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#18106_changed#18114 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#18118 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#18110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#18106, #changed#18110, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_1da33b0e87d84e269ceecdd66f79aaaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18,v19,v20)
        v3 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v3[v22,v21] <<Finch.initwrite(Inf)>>= v0[v22,v21]
            end
        end
        v4 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                if !isequal(ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf),Inf)
                    v4[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf)
                end
            end
        end
        for v25 = 1:v17
            for v26 = 1:v18
                if !isequal(v4[v26,v25],Inf)
                    v0[v26,v25] := v1[v26,v25]
                end
            end
        end
        v5 .= Inf
        for v27 = 1:v17
            for v28 = 1:v18
                if !isequal(v4[v28,v27],Inf)
                    for v29 = 1:v14
                        v5[v29,v27] <<min>>= (v4[v28,v27] + v2[v29,v28])
                    end
                end
            end
        end
        for v30 = 1:v19
            for v31 = 1:v20
                v1[v31,v30] <<min>>= v5[v31,v30]
            end
        end
        v6 .= false
        for v32 = 1:v9
            for v33 = 1:v10
                v6[] |= !isequal(v0[v33,v32],v3[v33,v32])
            end
        end
        v7 .= false
        for v34 = 1:v11
            for v35 = 1:v12
                v7[] |= !isequal(v1[v35,v34],v0[v35,v34])
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= Finch.or(v6[],v7[])
        return v0,v8,v1,v2
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1, 1)))

function multi_source_sssp(G, S)
    local D, _changed_18119, _D_prev_18106, D_new, _changed_18110, __D_prev_18106_prev_18111, _active_18107, __D_prev_18106_changed_18114, _D_changed_18118
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_18119 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_18119, D, G, ) = kernel_69d0be2124ee4318b600645eb49a9435(S, G, D, _changed_18119, finch_size(S, 0), finch_size(S, 1))
    while _changed_18119[]
        _changed_18119 = glam_release!(_changed_18119, glam_args)
        _D_prev_18106 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _changed_18110 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_18106, _changed_18110, D, G, ) = kernel_21266acaad2e4e5ea2c6f1de17da3ac3(D, G, _D_prev_18106, D_new, _changed_18110, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        D_new = glam_release!(D_new, glam_args)
        while _changed_18110[]
            _changed_18110 = glam_release!(_changed_18110, glam_args)
            __D_prev_18106_prev_18111 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18106, 0), finch_size(_D_prev_18106, 1), ))
            _active_18107 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_18106, 0), finch_size(_D_prev_18106, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_18106, 0), finch_size(_D_prev_18106, 1), ))
            __D_prev_18106_changed_18114 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_changed_18118 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_18110 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_prev_18106, _changed_18110, D, G, ) = kernel_1da33b0e87d84e269ceecdd66f79aaaa(_D_prev_18106, D, G, __D_prev_18106_prev_18111, _active_18107, D_new, __D_prev_18106_changed_18114, _D_changed_18118, _changed_18110, finch_size(_D_prev_18106, 0), finch_size(_D_prev_18106, 1), finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(_active_18107, 0), finch_size(_active_18107, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            __D_prev_18106_changed_18114 = glam_release!(__D_prev_18106_changed_18114, glam_args)
            __D_prev_18106_prev_18111 = glam_release!(__D_prev_18106_prev_18111, glam_args)
            _D_changed_18118 = glam_release!(_D_changed_18118, glam_args)
            _active_18107 = glam_release!(_active_18107, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_18110 = glam_release!(_changed_18110, glam_args)
        break
    end
    _changed_18119 = glam_release!(_changed_18119, glam_args)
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
