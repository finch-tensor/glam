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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15779 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#15779, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15801, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#15781, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_790e5c4ca21943b9b5e090d3b01ff8bd(v0,v1,v2,v3,v4,v6,v8)
        v2 .= Inf
        for v9 = 1:v4
            v2[v9] <<Finch.initwrite(Inf)>>= v0[v9]
        end
        v3 .= Inf
        for v10 = 1:v4
            if !isequal(v0[v10],Inf)
                for v11 = 1:v6
                    v3[v11] <<min>>= (v0[v10] + v1[v11,v10])
                end
            end
        end
        for v12 = 1:v8
            v0[v12] <<min>>= v3[v12]
        end
        return v2,v0,v3,v1
    end
end)

# block kernel 3
# arguments: ##G_T#15784_stored#15786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#15784_stored#15786, #D_prev#15781, #G_T#15784, #G_stored#15787, #changed#15791, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_60a6e01c62524a658741bb6876932c5d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 4
# arguments: #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15784_stored#15786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#15784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15781_prev#15792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#15798 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15781_prev#15792, ##G_T#15784_stored#15786, #D_new_prev#15798, #D_prev#15781, #G_T#15784, #G_stored#15787, #active#15782, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v11 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e121116adb744f8b8ad6fe746e8c06cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19)
        v7 .= Inf
        for v20 = 1:v10
            v7[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        v8 .= Inf
        for v21 = 1:v11
            v8[v21] <<Finch.initwrite(Inf)>>= v1[v21]
        end
        v9 .= Inf
        for v22 = 1:v10
            if !isequal(ifelse(!isequal(v0[v22],v2[v22]),v2[v22],Inf),Inf)
                v9[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v2[v22]),v2[v22],Inf)
            end
        end
        for v23 = 1:v19
            if !isequal(v9[v23],Inf)
                v0[v23] := v2[v23]
            end
        end
        return v7,v3,v8,v0,v4,v5,v9,v2,v6
    end
end)

# block kernel 5
# arguments: #G_T#15784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15782_stored#15785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15784_stored#15786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#15781_prev#15792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#15798 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#15788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#15789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#15790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15781_prev#15792, ##G_T#15784_stored#15786, #D_new_prev#15798, #D_prev#15781, #G_T#15784, #G_stored#15787, #active#15782, #push_pull_condition#15790, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b64ff94280ee429489c6f00608124c7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v5,v2,v6,v7,v0,v4,v8,v12,v9,v3
    end
end)

# block kernel 6
# arguments: #active#15782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#15784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15781_prev#15792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15784_stored#15786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#15798 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#15787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#15944 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#15781_prev#15792, ##G_T#15784_stored#15786, #D_new_prev#15798, #D_prev#15781, #G_T#15784, #G_stored#15787, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.ShortCircuitScalar{Inf, Float64}()
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c0bea22f2c174947af0415f7253d13e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        for v21 = 1:v12
            v10 .= Inf
            for v22 = 1:v11
                v10[] <<min>>= (v0[Finch.follow(v22)] + v1[v22,v21])
            end
            v9[v21] <<min>>= v10[]
        end
        return v2,v3,v4,v5,v1,v6,v7,v9,v8
    end
end)

# block kernel 7
# arguments: #active#15782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15781_prev#15792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15784_stored#15786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#15798 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15781_prev#15792, ##G_T#15784_stored#15786, #D_new_prev#15798, #D_prev#15781, #G_T#15784, #G_stored#15787, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_bd46613f4c5e4cb9973a9a171dfa3291(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v20 = 1:v10
            if !isequal(v0[v20],Inf)
                for v21 = 1:v12
                    v9[v21] <<min>>= (v0[v20] + v1[v21,v20])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15781 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15781_prev#15792 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#15798 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15784_stored#15786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#15784 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15781_changed#15794 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15797 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#15800 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#15784_stored#15786, #D_prev#15781, #G_T#15784, #G_stored#15787, #changed#15791, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_361eeb56a56147ce80dabcc6639ccf95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v22 = 1:v14
            v0[v22] <<min>>= v1[v22]
        end
        v9 .= false
        for v23 = 1:v15
            v9[] |= !isequal(v2[v23],v3[v23])
        end
        v10 .= false
        for v24 = 1:v13
            v10[] |= !isequal(v0[v24],v2[v24])
        end
        v11 .= false
        for v25 = 1:v14
            v11[] |= !isequal(v1[v25],v4[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(v9[],v10[]),v11[])
        return v5,v2,v6,v7,v12,v0,v1,v8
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function sssp(G, source)
    local _init_arg_15779, D, _changed_15801, _D_prev_15781, D_new, _G_T_15784, _G_stored_15787, __G_T_15784_stored_15786, _changed_15791, __D_prev_15781_prev_15792, _D_new_prev_15798, _active_15782, __active_15782_stored_15785, _push_pull_cost_15788, _push_pull_cost_15789, _push_pull_condition_15790, _short_circuit_15944, __D_prev_15781_changed_15794, _D_changed_15797, _D_new_changed_15800
    glam_args = (G, source, )
    _init_arg_15779 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_15779, G, source, ) = kernel_945eb76e515646e6917034b19f426cc2(G, source, _init_arg_15779)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15779[]))), Int(_init_arg_15779[])))
    _init_arg_15779 = glam_release!(_init_arg_15779, glam_args)
    _changed_15801 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_15801, D, G, ) = kernel_e692011a723e42549462e96471eeb699(D, source, G, _changed_15801)
    while _changed_15801[]
        _changed_15801 = glam_release!(_changed_15801, glam_args)
        _D_prev_15781 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        (_D_prev_15781, D, D_new, G, ) = kernel_790e5c4ca21943b9b5e090d3b01ff8bd(D, G, _D_prev_15781, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _G_T_15784 = glam_transpose(G, (1, 0,))
        _G_stored_15787 = glam_dimension_size(G, 1)
        __G_T_15784_stored_15786 = glam_dimension_size(_G_T_15784, 1)
        _changed_15791 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__G_T_15784_stored_15786, _D_prev_15781, _G_T_15784, _G_stored_15787, _changed_15791, D, D_new, G, ) = kernel_60a6e01c62524a658741bb6876932c5d(__G_T_15784_stored_15786, _D_prev_15781, _G_T_15784, _G_stored_15787, D, D_new, G, _changed_15791)
        while _changed_15791[]
            _changed_15791 = glam_release!(_changed_15791, glam_args)
            __D_prev_15781_prev_15792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15781, 0), ))
            _D_new_prev_15798 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_new, 0), ))
            _active_15782 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_15781, 0), ))
            (__D_prev_15781_prev_15792, __G_T_15784_stored_15786, _D_new_prev_15798, _D_prev_15781, _G_T_15784, _G_stored_15787, _active_15782, D, G, ) = kernel_e121116adb744f8b8ad6fe746e8c06cc(_D_prev_15781, D_new, D, __G_T_15784_stored_15786, _G_T_15784, _G_stored_15787, G, __D_prev_15781_prev_15792, _D_new_prev_15798, _active_15782, finch_size(_D_prev_15781, 0), finch_size(D_new, 0), finch_size(_active_15782, 0))
            D_new = glam_release!(D_new, glam_args)
            __active_15782_stored_15785 = glam_dimension_size(_active_15782, 0)
            _push_pull_cost_15788 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_cost_15789 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _push_pull_condition_15790 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_prev_15781_prev_15792, __G_T_15784_stored_15786, _D_new_prev_15798, _D_prev_15781, _G_T_15784, _G_stored_15787, _active_15782, _push_pull_condition_15790, D, G, ) = kernel_b64ff94280ee429489c6f00608124c7b(_G_T_15784, __active_15782_stored_15785, __G_T_15784_stored_15786, G, _G_stored_15787, __D_prev_15781_prev_15792, _D_new_prev_15798, _D_prev_15781, _active_15782, D, _push_pull_cost_15788, _push_pull_cost_15789, _push_pull_condition_15790)
            __active_15782_stored_15785 = glam_release!(__active_15782_stored_15785, glam_args)
            _push_pull_cost_15788 = glam_release!(_push_pull_cost_15788, glam_args)
            _push_pull_cost_15789 = glam_release!(_push_pull_cost_15789, glam_args)
            if _push_pull_condition_15790[]
                _push_pull_condition_15790 = glam_release!(_push_pull_condition_15790, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_15784, 0), ))
                _short_circuit_15944 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__D_prev_15781_prev_15792, __G_T_15784_stored_15786, _D_new_prev_15798, _D_prev_15781, _G_T_15784, _G_stored_15787, D, D_new, G, ) = kernel_c0bea22f2c174947af0415f7253d13e3(_active_15782, _G_T_15784, __D_prev_15781_prev_15792, __G_T_15784_stored_15786, _D_new_prev_15798, _D_prev_15781, _G_stored_15787, D, G, D_new, _short_circuit_15944, finch_size(_active_15782, 0), finch_size(_G_T_15784, 0))
                _active_15782 = glam_release!(_active_15782, glam_args)
                _short_circuit_15944 = glam_release!(_short_circuit_15944, glam_args)
            else
                _push_pull_condition_15790 = glam_release!(_push_pull_condition_15790, glam_args)
                D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                (__D_prev_15781_prev_15792, __G_T_15784_stored_15786, _D_new_prev_15798, _D_prev_15781, _G_T_15784, _G_stored_15787, D, D_new, G, ) = kernel_bd46613f4c5e4cb9973a9a171dfa3291(_active_15782, G, __D_prev_15781_prev_15792, __G_T_15784_stored_15786, _D_new_prev_15798, _D_prev_15781, _G_T_15784, _G_stored_15787, D, D_new, finch_size(_active_15782, 0), finch_size(G, 1))
                _active_15782 = glam_release!(_active_15782, glam_args)
            end
            __D_prev_15781_changed_15794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_changed_15797 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_new_changed_15800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _changed_15791 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_15784_stored_15786, _D_prev_15781, _G_T_15784, _G_stored_15787, _changed_15791, D, D_new, G, ) = kernel_361eeb56a56147ce80dabcc6639ccf95(D, D_new, _D_prev_15781, __D_prev_15781_prev_15792, _D_new_prev_15798, __G_T_15784_stored_15786, _G_T_15784, _G_stored_15787, G, __D_prev_15781_changed_15794, _D_changed_15797, _D_new_changed_15800, _changed_15791, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_15781, 0))
            __D_prev_15781_changed_15794 = glam_release!(__D_prev_15781_changed_15794, glam_args)
            __D_prev_15781_prev_15792 = glam_release!(__D_prev_15781_prev_15792, glam_args)
            _D_changed_15797 = glam_release!(_D_changed_15797, glam_args)
            _D_new_changed_15800 = glam_release!(_D_new_changed_15800, glam_args)
            _D_new_prev_15798 = glam_release!(_D_new_prev_15798, glam_args)
        end
        _changed_15791 = glam_release!(_changed_15791, glam_args)
        break
    end
    _changed_15801 = glam_release!(_changed_15801, glam_args)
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
