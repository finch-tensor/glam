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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19555 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#19555, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#19531, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = 1
        v5 = 1
        v7 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_0a56d3f3ab884811ab705d566cca6c7c(v0,v1,v2,v3,v4,v5,v7,v10,v11)
        v2 .= Inf
        for v12 = 1:v4
            for v13 = 1:v5
                v2[v13,v12] <<Finch.initwrite(Inf)>>= v0[v13,v12]
            end
        end
        v3 .= Inf
        for v14 = 1:v4
            for v15 = 1:v5
                if !isequal(v0[v15,v14],Inf)
                    for v16 = 1:v7
                        v3[v16,v14] <<min>>= (v0[v15,v14] + v1[v16,v15])
                    end
                end
            end
        end
        for v17 = 1:v10
            for v18 = 1:v11
                v0[v18,v17] <<min>>= v3[v18,v17]
            end
        end
        return v2,v0,v3,v1
    end
end)

# block kernel 2
# arguments: ##G_T#19535_stored#19537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#19535 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19542 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19535_stored#19537, #D_prev#19531, #G_T#19535, #G_stored#19538, #changed#19542, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56af31d375f64544b77784c06d3e6ffe(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 3
# arguments: #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19535_stored#19537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19535 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19531_prev#19543 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#19551 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19532 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#19531_prev#19543, ##G_T#19535_stored#19537, #D_new_prev#19551, #D_prev#19531, #G_T#19535, #G_stored#19538, #active#19532, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v12 = 1
        v13 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_b07023c84b304e68adbccdab84f0dfed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v24,v25)
        v7 .= Inf
        for v26 = 1:v10
            for v27 = 1:v11
                v7[v27,v26] <<Finch.initwrite(Inf)>>= v0[v27,v26]
            end
        end
        v8 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v8[v29,v28] <<Finch.initwrite(Inf)>>= v1[v29,v28]
            end
        end
        v9 .= Inf
        for v30 = 1:v10
            for v31 = 1:v11
                if !isequal(ifelse(!isequal(v0[v31,v30],v2[v31,v30]),v2[v31,v30],Inf),Inf)
                    v9[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v2[v31,v30]),v2[v31,v30],Inf)
                end
            end
        end
        for v32 = 1:v24
            for v33 = 1:v25
                if !isequal(v9[v33,v32],Inf)
                    v0[v33,v32] := v2[v33,v32]
                end
            end
        end
        return v7,v3,v8,v0,v4,v5,v9,v2,v6
    end
end)

# block kernel 4
# arguments: #active#19532 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#19535 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19532_stored#19536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19535_stored#19537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#19531_prev#19543 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#19551 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#19539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#19540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#19531_prev#19543, ##G_T#19535_stored#19537, #D_new_prev#19551, #D_prev#19531, #G_T#19535, #G_stored#19538, #active#19532, #push_pull_condition#19541, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a6f65fd901cd44ca9dc1541193042495(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v6,v3,v7,v8,v1,v5,v0,v12,v9,v4
    end
end)

# block kernel 5
# arguments: #active#19532 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#19535 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19531_prev#19543 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19535_stored#19537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#19551 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#19721 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#19531_prev#19543, ##G_T#19535_stored#19537, #D_new_prev#19551, #D_prev#19531, #G_T#19535, #G_stored#19538, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.ShortCircuitScalar{Inf, Float64}()
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_1e03114db22345998ae1a343f0705649(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v27 = 1:v11
            for v28 = 1:v13
                v10 .= Inf
                for v29 = 1:v12
                    v10[] <<min>>= (v0[Finch.follow(v29),v27] + v1[v29,v28])
                end
                v9[v28,v27] <<min>>= v10[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v9,v8
    end
end)

# block kernel 6
# arguments: #active#19532 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19531_prev#19543 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19535_stored#19537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#19551 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#19535 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#19531_prev#19543, ##G_T#19535_stored#19537, #D_new_prev#19551, #D_prev#19531, #G_T#19535, #G_stored#19538, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_85ad11b87aca4e95954b7957c1fd0c61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v26 = 1:v10
            for v27 = 1:v11
                if !isequal(v0[v27,v26],Inf)
                    for v28 = 1:v13
                        v9[v28,v26] <<min>>= (v0[v27,v26] + v1[v28,v27])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1
    end
end)

# block kernel 7
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19531 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19531_prev#19543 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#19551 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19535_stored#19537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19535 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19531_changed#19546 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#19550 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#19554 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#19542 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19535_stored#19537, #D_prev#19531, #G_T#19535, #G_stored#19538, #changed#19542, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_c1131ae5544842c68cde436d4f84b935(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v15
            for v28 = 1:v16
                v0[v28,v27] <<min>>= v1[v28,v27]
            end
        end
        v9 .= false
        for v29 = 1:v17
            for v30 = 1:v18
                v9[] |= !isequal(v2[v30,v29],v3[v30,v29])
            end
        end
        v10 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                v10[] |= !isequal(v0[v32,v31],v2[v32,v31])
            end
        end
        v11 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                v11[] |= !isequal(v1[v34,v33],v4[v34,v33])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(v9[],v10[]),v11[])
        return v5,v2,v6,v7,v12,v0,v1,v8
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1, 1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))

function multi_source_sssp(G, S)
    local D, _changed_19555, _D_prev_19531, D_new, _G_T_19535, _G_stored_19538, __G_T_19535_stored_19537, _changed_19542, __D_prev_19531_prev_19543, _D_new_prev_19551, _active_19532, __active_19532_stored_19536, _push_pull_cost_19539, _push_pull_cost_19540, _push_pull_condition_19541, _short_circuit_19721, __D_prev_19531_changed_19546, _D_changed_19550, _D_new_changed_19554
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_19555 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_19555, D, G, ) = kernel_69d0be2124ee4318b600645eb49a9435(S, G, D, _changed_19555, finch_size(S, 0), finch_size(S, 1))
    while _changed_19555[]
        _changed_19555 = glam_release!(_changed_19555, glam_args)
        _D_prev_19531 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        (_D_prev_19531, D, D_new, G, ) = kernel_0a56d3f3ab884811ab705d566cca6c7c(D, G, _D_prev_19531, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _G_T_19535 = glam_transpose(G, (1, 0,))
        _G_stored_19538 = glam_dimension_size(G, 1)
        __G_T_19535_stored_19537 = glam_dimension_size(_G_T_19535, 1)
        _changed_19542 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_19535_stored_19537, _D_prev_19531, _G_T_19535, _G_stored_19538, _changed_19542, D, D_new, G, ) = kernel_56af31d375f64544b77784c06d3e6ffe(__G_T_19535_stored_19537, _D_prev_19531, _G_T_19535, _G_stored_19538, D, D_new, G, _changed_19542)
        while _changed_19542[]
            _changed_19542 = glam_release!(_changed_19542, glam_args)
            __D_prev_19531_prev_19543 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_19531, 0), finch_size(_D_prev_19531, 1), ))
            _D_new_prev_19551 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
            _active_19532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_19531, 0), finch_size(_D_prev_19531, 1), ))
            (__D_prev_19531_prev_19543, __G_T_19535_stored_19537, _D_new_prev_19551, _D_prev_19531, _G_T_19535, _G_stored_19538, _active_19532, D, G, ) = kernel_b07023c84b304e68adbccdab84f0dfed(_D_prev_19531, D_new, D, __G_T_19535_stored_19537, _G_T_19535, _G_stored_19538, G, __D_prev_19531_prev_19543, _D_new_prev_19551, _active_19532, finch_size(_D_prev_19531, 0), finch_size(_D_prev_19531, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_19532, 0), finch_size(_active_19532, 1))
            D_new = glam_release!(D_new, glam_args)
            __active_19532_stored_19536 = glam_dimension_size(_active_19532, 1)
            _push_pull_cost_19539 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_19540 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_19541 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_prev_19531_prev_19543, __G_T_19535_stored_19537, _D_new_prev_19551, _D_prev_19531, _G_T_19535, _G_stored_19538, _active_19532, _push_pull_condition_19541, D, G, ) = kernel_a6f65fd901cd44ca9dc1541193042495(_active_19532, _G_T_19535, __active_19532_stored_19536, __G_T_19535_stored_19537, G, _G_stored_19538, __D_prev_19531_prev_19543, _D_new_prev_19551, _D_prev_19531, D, _push_pull_cost_19539, _push_pull_cost_19540, _push_pull_condition_19541)
            __active_19532_stored_19536 = glam_release!(__active_19532_stored_19536, glam_args)
            _push_pull_cost_19539 = glam_release!(_push_pull_cost_19539, glam_args)
            _push_pull_cost_19540 = glam_release!(_push_pull_cost_19540, glam_args)
            if _push_pull_condition_19541[]
                _push_pull_condition_19541 = glam_release!(_push_pull_condition_19541, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19532, 0), finch_size(_G_T_19535, 0), ))
                _short_circuit_19721 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__D_prev_19531_prev_19543, __G_T_19535_stored_19537, _D_new_prev_19551, _D_prev_19531, _G_T_19535, _G_stored_19538, D, D_new, G, ) = kernel_1e03114db22345998ae1a343f0705649(_active_19532, _G_T_19535, __D_prev_19531_prev_19543, __G_T_19535_stored_19537, _D_new_prev_19551, _D_prev_19531, _G_stored_19538, D, G, D_new, _short_circuit_19721, finch_size(_active_19532, 0), finch_size(_active_19532, 1), finch_size(_G_T_19535, 0))
                _active_19532 = glam_release!(_active_19532, glam_args)
                _short_circuit_19721 = glam_release!(_short_circuit_19721, glam_args)
            else
                _push_pull_condition_19541 = glam_release!(_push_pull_condition_19541, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19532, 0), finch_size(G, 1), ))
                (__D_prev_19531_prev_19543, __G_T_19535_stored_19537, _D_new_prev_19551, _D_prev_19531, _G_T_19535, _G_stored_19538, D, D_new, G, ) = kernel_85ad11b87aca4e95954b7957c1fd0c61(_active_19532, G, __D_prev_19531_prev_19543, __G_T_19535_stored_19537, _D_new_prev_19551, _D_prev_19531, _G_T_19535, _G_stored_19538, D, D_new, finch_size(_active_19532, 0), finch_size(_active_19532, 1), finch_size(G, 1))
                _active_19532 = glam_release!(_active_19532, glam_args)
            end
            __D_prev_19531_changed_19546 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_changed_19550 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_new_changed_19554 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_19542 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_19535_stored_19537, _D_prev_19531, _G_T_19535, _G_stored_19538, _changed_19542, D, D_new, G, ) = kernel_c1131ae5544842c68cde436d4f84b935(D, D_new, _D_prev_19531, __D_prev_19531_prev_19543, _D_new_prev_19551, __G_T_19535_stored_19537, _G_T_19535, _G_stored_19538, G, __D_prev_19531_changed_19546, _D_changed_19550, _D_new_changed_19554, _changed_19542, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_19531, 0), finch_size(_D_prev_19531, 1))
            __D_prev_19531_changed_19546 = glam_release!(__D_prev_19531_changed_19546, glam_args)
            __D_prev_19531_prev_19543 = glam_release!(__D_prev_19531_prev_19543, glam_args)
            _D_changed_19550 = glam_release!(_D_changed_19550, glam_args)
            _D_new_changed_19554 = glam_release!(_D_new_changed_19554, glam_args)
            _D_new_prev_19551 = glam_release!(_D_new_prev_19551, glam_args)
        end
        _changed_19542 = glam_release!(_changed_19542, glam_args)
        break
    end
    _changed_19555 = glam_release!(_changed_19555, glam_args)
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
