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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2580 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2580, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#2612 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2613, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_f21c4793a8b640e383258660b004ef78(v0,v1,v2,v3,v4,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= true
        for v8 = 1:v6
            for v9 = 1:v7
                v3[] &= (0 <= v2[v9,v8])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v0,v2
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#2586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#2596 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2611 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2611, #delta#2582, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_c99ccd189110441f8435ee886c9fdbf7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v2 .= 0.0
        for v11 = 1:v8
            for v12 = 1:v9
                v2[] += ifelse(!isequal(v0[v12,v11],Inf),abs(v0[v12,v11]),0.0)
            end
        end
        v3 .= 0
        for v13 = 1:v8
            for v14 = 1:v9
                v3[] += !isequal(v0[v14,v13],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v15 = 1:v10
            v5[] <<min>>= v1[v15]
        end
        v6 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v6[] &= Finch.or(isequal(v0[v17,v16],Inf),!((v4[] <= v0[v17,v16])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 3
# arguments: #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2598 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#2597, #condition#2603, #delta#2582, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ef30b3b399bc471ba7608171dc092be9(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2603 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2697 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2698 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#2597, #condition#2603, #delta#2582, #init_arg#2697, #init_arg#2698, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_4a29e29d39f54249a0b6d0966d32f2a9(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v6,v7,v4,v5,v0
    end
end)

# block kernel 5
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2603 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2643_staged#2840 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#2643, #bucket#2597, #condition#2603, #delta#2582, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e3c6a37bfe234447bad6acf69c65008f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v14)
        v7 .= Inf
        for v15 = 1:v8
            for v16 = 1:v9
                if !isequal(v0[v16,v15],Inf)
                    v7[v15,v16] <<Finch.initwrite(Inf)>>= v0[v16,v15]
                end
            end
        end
        v6 .= Inf
        for v17 = 1:v13
            for v18 = 1:v14
                if !isequal(v7[v18,v17],Inf)
                    v6[v18,v17] <<Finch.initwrite(Inf)>>= v7[v18,v17]
                end
            end
        end
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

# block kernel 6
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2603 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#2643_stored#2645, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #condition#2603, #delta#2582, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_cedcaa4ecd2645689ca12732ecbf1318(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v17 = 1:v10
            for v18 = 1:v11
                if !isequal(!isequal(v0[v18,v17],Inf),false)
                    v9[v18,v17] <<Finch.initwrite(false)>>= !isequal(v0[v18,v17],Inf)
                end
            end
        end
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 7
# arguments: #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2599 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #condition#2602, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_0bd7d31b92474a8fabd5bb5c376b4551(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v23 = 1:v15
            if !isequal(ifelse(Finch.and((v3[v23] >= v10[]),(v3[v23] < v11[])),v3[v23],Inf),Inf)
                v12[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v23] >= v10[]),(v3[v23] < v11[])),v3[v23],Inf)
            end
        end
        v13 .= 0
        for v24 = 1:v22
            v13[] += !isequal(v12[v24],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v12,v6,v7,v8,v1,v14,v2,v11,v10,v0,v3,v9
    end
end)

# block kernel 8
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_f7d870d92f854136868e837934ffa91a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v13[v23] <<Finch.initwrite(Inf)>>= v0[v23]
            end
        end
        return v13,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 9
# arguments: #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_stored#2644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2648 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #push_pull_condition#2649, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2ebc47a11a44575a86788b76c240263(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v5,v2,v6,v7,v0,v8,v4,v9,v10,v11,v12,v17,v13,v14,v3
    end
end)

# block kernel 10
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3052 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d2a735b2fa704e5a9ad30892c1cb76ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v26 = 1:v17
            v15 .= Inf
            for v27 = 1:v16
                v15[] <<min>>= (v0[Finch.follow(v27)] + v1[v27,v26])
            end
            if !isequal(v15[],Inf)
                v14[v26] <<min>>= v15[]
            end
        end
        return v2,v3,v4,v14,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 11
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_afeebd296fd743709ab8f4f9054fbbba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v25 = 1:v15
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v1[v26,v25]),Inf)
                        v14[v26] <<min>>= (v0[v25] + v1[v26,v25])
                    end
                end
            end
        end
        return v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 12
# arguments: #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2599 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #condition#2602, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_37200fc1ea54499c8277cad7d8eabe83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v26)
        v14 .= Inf
        for v27 = 1:v17
            if !isequal(ifelse(Finch.and(Finch.and((v0[v27] >= v1[]),(v0[v27] < v2[])),!isequal(min(v0[v27],v3[v27]),v3[v27])),v0[v27],Inf),Inf)
                v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v27] >= v1[]),(v0[v27] < v2[])),!isequal(min(v0[v27],v3[v27]),v3[v27])),v0[v27],Inf)
            end
        end
        for v28 = 1:v17
            v3[v28] <<min>>= v0[v28]
        end
        v15 .= 0
        for v29 = 1:v26
            v15[] += !isequal(v14[v29],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v14,v0,v7,v8,v9,v10,v16,v11,v2,v1,v12,v3,v13
    end
end)

# block kernel 13
# arguments: ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#2615 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2625 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #active_result#2625, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_7ee39981cadc463182a323311013088b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v27)
        v15 .= false
        for v29 = 1:v17
            if !isequal(!isequal(v0[v29],v1[v29]),false)
                v15[v29] <<Finch.initwrite(false)>>= !isequal(v0[v29],v1[v29])
            end
        end
        for v30 = 1:v27
            if v15[v30]
                v0[v30] := v1[v30]
            end
        end
        v16 .= false
        for v31 = 1:v27
            if !isequal(v15[v31],false)
                for v32 = 1:v20
                    if !isequal(Finch.and(v15[v31],v2[v32,v31]),false)
                        v16[v32] |= Finch.and(v15[v31],v2[v32,v31])
                    end
                end
            end
        end
        return v0,v3,v4,v1,v5,v6,v2,v7,v16,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: ##active_result#2625_stored#2651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_stored#2652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#2625 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2657 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #active_result#2625, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #push_pull_condition#2657, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_371810b0eea545489e44cf98ee80cfc3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v3,v8,v9,v1,v10,v5,v11,v12,v13,v14,v15,v20,v16,v17,v4
    end
end)

# block kernel 15
# arguments: #active_result#2625 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2585_new#2622 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3289 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2584_prev#2614, ##D_reached#2585_new#2622, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #active_result#2625, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_bd487a854c794d1c8cf479624003cd01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v30 = 1:v18
            if !isequal(v0[v30],false)
                v17 .= Inf
                for v31 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v30],0,Inf) + v1[Finch.follow(v31)] + v2[v31,v30])
                end
                if !isequal(v17[],Inf)
                    v16[v30] <<min>>= v17[]
                end
            end
        end
        return v3,v16,v4,v5,v6,v2,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 16
# arguments: #active_result#2625 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2622 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#2584_prev#2614, ##D_reached#2585_new#2622, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #active_result#2625, #bucket#2597, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_dd68cfda6fa04dd8b12f6590c726b203(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v29 = 1:v18
            if !isequal(v1[v29],Inf)
                for v30 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v30)],0,Inf) + v1[v29] + v2[v30,v29]),Inf)
                        v16[v30] <<min>>= (ifelse(v0[Finch.follow(v30)],0,Inf) + v1[v29] + v2[v30,v29])
                    end
                end
            end
        end
        return v3,v16,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v2
    end
end)

# block kernel 17
# arguments: #active_result#2625 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2585_new#2622 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2614 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2585_merged#2623 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2599 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2584_prev#2614, ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #D_frontier#2584, #D_reached#2585, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #condition#2602, #delta#2582, #hi#2601, #lo#2600, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_55e3636aea7645cd8fd864243e82ec27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31,v32)
        v16 .= Inf
        for v33 = 1:v20
            if !isequal(ifelse(v0[v33],v1[v33],v2[v33]),Inf)
                v16[v33] <<Finch.initwrite(Inf)>>= ifelse(v0[v33],v1[v33],v2[v33])
            end
        end
        v17 .= Inf
        for v34 = 1:v31
            if !isequal(ifelse(Finch.and(Finch.and((v16[v34] >= v3[]),(v16[v34] < v4[])),!isequal(min(v16[v34],v5[v34]),v5[v34])),v16[v34],Inf),Inf)
                v17[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v34] >= v3[]),(v16[v34] < v4[])),!isequal(min(v16[v34],v5[v34]),v5[v34])),v16[v34],Inf)
            end
        end
        for v35 = 1:v31
            v5[v35] <<min>>= v16[v35]
        end
        v18 .= 0
        for v36 = 1:v32
            v18[] += !isequal(v17[v36],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v17,v16,v9,v10,v11,v12,v19,v13,v4,v3,v14,v5,v15
    end
end)

# block kernel 18
# arguments: #bucket#2597 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2643_stored#2645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2650_stored#2653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2643 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2624 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#2598 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2643_stored#2645, ##G_T#2650_stored#2653, #G_T#2643, #G_nonfill#2624, #G_stored#2646, #bucket#2597, #condition#2603, #delta#2582, #start#2583, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
    Finch.@finch_kernel function kernel_ae2d83b4a1a740c5af655101ab0d0c28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v10 .= 0
        for v19 = 1:v12
            v10[] += Finch.and((v1[v19] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v19],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

# block kernel 19
# arguments: #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2605 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3a0534b99b524395ad60397b369c8cfd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v16 = 1:v9
            for v17 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf),Inf)
                    v4[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf)
                end
            end
        end
        v5 .= Inf
        for v18 = 1:v9
            for v19 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 0
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 20
# arguments: #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2606 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2584, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_cf71e88382434700a88cf067710fd4c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            if !isequal(ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf),Inf)
                v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
            end
        end
        v9 .= 0
        for v18 = 1:v16
            v9[] += !isequal(v8[v18],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v5,v1,v10,v2,v7,v6,v0,v3
    end
end)

# block kernel 21
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2606 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2584_prev#2616, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_591d0adaf82c467b84641bdaa195228b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v15
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        v0 .= Inf
        for v23 = 1:v20
            if !isequal(ifelse(Finch.and(Finch.and((v10[v23] >= v2[]),(v10[v23] < v3[])),!isequal(min(v10[v23],v4[v23]),v4[v23])),v10[v23],Inf),Inf)
                v0[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v23] >= v2[]),(v10[v23] < v3[])),!isequal(min(v10[v23],v4[v23]),v4[v23])),v10[v23],Inf)
            end
        end
        for v24 = 1:v20
            v4[v24] <<min>>= v10[v24]
        end
        v11 .= 0
        for v25 = 1:v13
            v11[] += !isequal(v0[v25],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 22
# arguments: #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2700 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2701 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#2584_prev#2616, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #init_arg#2700, #init_arg#2701, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d0ede00b221846bab3b77a19a44dd76f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v12,v13,v9,v10,v11
    end
end)

# block kernel 23
# arguments: #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2590_T#2658_staged#3586 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2584_prev#2616, ##G_L#2590_T#2658, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_8667c02fec32461c9794f10d41b2f66d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v13 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                if !isequal(v0[v27,v26],Inf)
                    v13[v26,v27] <<Finch.initwrite(Inf)>>= v0[v27,v26]
                end
            end
        end
        v12 .= Inf
        for v28 = 1:v24
            for v29 = 1:v25
                if !isequal(v13[v29,v28],Inf)
                    v12[v29,v28] <<Finch.initwrite(Inf)>>= v13[v29,v28]
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 24
# arguments: #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_nonfill#2638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#2584_prev#2616, ##G_L#2590_T#2658, ##G_L#2590_nonfill#2638, ##G_L#2590_stored#2662, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_6dcb43307ed4472f9d7519e66dd8d56d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                if !isequal(!isequal(v0[v28,v27],Inf),false)
                    v14[v28,v27] <<Finch.initwrite(false)>>= !isequal(v0[v28,v27],Inf)
                end
            end
        end
        return v1,v2,v14,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 25
# arguments: ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_nonfill#2638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_L#2590_T#2658_stored#2661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2617 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_L#2590_T#2658_stored#2661, ##D_frontier#2584_prev#2616, ##G_L#2590_T#2658, ##G_L#2590_nonfill#2638, ##G_L#2590_stored#2662, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2639, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_9724592287304507841984409822d017(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v29)
        v15 .= false
        for v31 = 1:v17
            if !isequal(!isequal(v0[v31],v1[v31]),false)
                v15[v31] <<Finch.initwrite(false)>>= !isequal(v0[v31],v1[v31])
            end
        end
        for v32 = 1:v29
            if v15[v32]
                v0[v32] := v1[v32]
            end
        end
        v16 .= false
        for v33 = 1:v29
            if !isequal(v15[v33],false)
                for v34 = 1:v20
                    if !isequal(Finch.and(v15[v33],v2[v34,v33]),false)
                        v16[v34] |= Finch.and(v15[v33],v2[v34,v33])
                    end
                end
            end
        end
        return v3,v0,v4,v2,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 26
# arguments: ##active_result#2639_stored#2659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_stored#2660 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2658_stored#2661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_nonfill#2638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2663 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2664 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2590_T#2658_stored#2661, ##D_frontier#2584_prev#2616, ##G_L#2590_T#2658, ##G_L#2590_nonfill#2638, ##G_L#2590_stored#2662, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2639, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #push_pull_condition#2665, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_97d26772bff849bfaacbbfdebad1538e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v3,v6,v1,v7,v5,v8,v9,v10,v4,v11,v12,v13,v14,v15,v20,v16,v17
    end
end)

# block kernel 27
# arguments: #active_result#2639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2590_T#2658_stored#2661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_nonfill#2638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2636 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#3782 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_L#2590_T#2658_stored#2661, ##D_frontier#2584_prev#2616, ##D_reached#2585_new#2636, ##G_L#2590_T#2658, ##G_L#2590_nonfill#2638, ##G_L#2590_stored#2662, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2639, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_cd444498bf484933a1095ec93945bb36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],false)
                v17 .= Inf
                for v33 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v32],0,Inf) + v1[Finch.follow(v33)] + v2[v33,v32])
                end
                if !isequal(v17[],Inf)
                    v16[v32] <<min>>= v17[]
                end
            end
        end
        return v3,v4,v16,v2,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 28
# arguments: #active_result#2639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2590_T#2658_stored#2661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2636 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_L#2590_T#2658_stored#2661, ##D_frontier#2584_prev#2616, ##D_reached#2585_new#2636, ##G_L#2590_T#2658, ##G_L#2590_nonfill#2638, ##G_L#2590_stored#2662, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2639, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_57555e40fe244a839edb263cd3b51e80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v31 = 1:v18
            if !isequal(v1[v31],Inf)
                for v32 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31]),Inf)
                        v16[v32] <<min>>= (ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31])
                    end
                end
            end
        end
        return v3,v4,v16,v5,v6,v7,v8,v9,v2,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 29
# arguments: #active_result#2639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2585_new#2636 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_L#2590_T#2658_stored#2661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2658 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2585_merged#2637 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2606 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2590_T#2658_stored#2661, ##D_frontier#2584_prev#2616, ##G_L#2590_T#2658, ##G_L#2590_nonfill#2638, ##G_L#2590_stored#2662, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_3769092b0e89484cb74dd2645f2b72b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v33,v34)
        v16 .= Inf
        for v35 = 1:v20
            if !isequal(ifelse(v0[v35],v1[v35],v2[v35]),Inf)
                v16[v35] <<Finch.initwrite(Inf)>>= ifelse(v0[v35],v1[v35],v2[v35])
            end
        end
        v17 .= Inf
        for v36 = 1:v33
            if !isequal(ifelse(Finch.and(Finch.and((v16[v36] >= v3[]),(v16[v36] < v4[])),!isequal(min(v16[v36],v5[v36]),v5[v36])),v16[v36],Inf),Inf)
                v17[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v36] >= v3[]),(v16[v36] < v4[])),!isequal(min(v16[v36],v5[v36]),v5[v36])),v16[v36],Inf)
            end
        end
        for v37 = 1:v33
            v5[v37] <<min>>= v16[v37]
        end
        v18 .= 0
        for v38 = 1:v34
            v18[] += !isequal(v17[v38],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v17,v16,v11,v12,v13,v19,v14,v4,v3,v15,v5
    end
end)

# block kernel 30
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#2605 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2584_prev#2618, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ed0a54a123354d92b9993b5a8fd134d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v12
            if !isequal(ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf),Inf)
                v8[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf)
            end
        end
        v9 .= Inf
        for v20 = 1:v17
            if !isequal(v8[v20],Inf)
                for v21 = 1:v14
                    if !isequal((v8[v20] + v3[v21,v20]),Inf)
                        v9[v21] <<min>>= (v8[v20] + v3[v21,v20])
                    end
                end
            end
        end
        for v22 = 1:v18
            v0[v22] <<min>>= v9[v22]
        end
        v4[] += 1
        v10 .= 0
        for v23 = 1:v12
            v10[] += Finch.and((v0[v23] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v23],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 31
# arguments: #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2703 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2704 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#2584_prev#2618, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #init_arg#2703, #init_arg#2704, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_949f3d2b8af942e0963031e7db7d8c9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v0,v4,v5,v6,v9,v10,v7,v8
    end
end)

# block kernel 32
# arguments: #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2590_T#2666_staged#3973 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2584_prev#2618, ##G_L#2590_T#2666, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_c16208edb79e4b7c91b0f04c11b52033(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v21)
        v10 .= Inf
        for v22 = 1:v11
            for v23 = 1:v12
                if !isequal(v0[v23,v22],Inf)
                    v10[v22,v23] <<Finch.initwrite(Inf)>>= v0[v23,v22]
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v20
            for v25 = 1:v21
                if !isequal(v10[v25,v24],Inf)
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= v10[v25,v24]
                end
            end
        end
        return v1,v9,v2,v3,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 33
# arguments: #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2706 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2707 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_frontier#2584_prev#2618, ##G_L#2590_T#2666, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #init_arg#2706, #init_arg#2707, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_3a63627177604ff1931f12195d72496a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v11,v12,v9,v10
    end
end)

# block kernel 34
# arguments: #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_staged#4046 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_L#2590_T#2666, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_d1939ef9dddf4016912e72c3ab573401(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v24,v25)
        v12 .= Inf
        for v26 = 1:v13
            for v27 = 1:v14
                if !isequal(v0[v27,v26],Inf)
                    v12[v26,v27] <<Finch.initwrite(Inf)>>= v0[v27,v26]
                end
            end
        end
        v11 .= Inf
        for v28 = 1:v24
            for v29 = 1:v25
                if !isequal(v12[v29,v28],Inf)
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= v12[v29,v28]
                end
            end
        end
        return v1,v11,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 35
# arguments: #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_L#2590_T#2666_stored#2668, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_6eb9f77e37254675a8567742000d5f18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v28 = 1:v15
            for v29 = 1:v16
                if !isequal(!isequal(v0[v29,v28],Inf),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],Inf)
                end
            end
        end
        return v1,v2,v3,v14,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 36
# arguments: #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_3b3419bb24bb498e93c29ba95529faf6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v32 = 1:v17
            for v33 = 1:v18
                if !isequal(!isequal(v0[v33,v32],Inf),false)
                    v16[v33,v32] <<Finch.initwrite(false)>>= !isequal(v0[v33,v32],Inf)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v16,v8,v9,v10,v0,v11,v12,v13,v14,v15
    end
end)

# block kernel 37
# arguments: #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2606 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_5e1d6864bdd7410ab10e5cf61d1d7344(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v19 .= Inf
        for v38 = 1:v22
            if !isequal(ifelse(Finch.and((v3[v38] >= v17[]),(v3[v38] < v18[])),v3[v38],Inf),Inf)
                v19[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v38] >= v17[]),(v3[v38] < v18[])),v3[v38],Inf)
            end
        end
        v20 .= 0
        for v39 = 1:v37
            v20[] += !isequal(v19[v39],Inf)
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v19,v14,v15,v16,v1,v21,v2,v18,v17,v0,v3
    end
end)

# block kernel 38
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #G_H#2593, #G_L#2590, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
    Finch.@finch_kernel function kernel_faeeb493631d4073b8ef91dc9abfecdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= Inf
        for v36 = 1:v20
            if !isequal(v0[v36],Inf)
                v19[v36] <<Finch.initwrite(Inf)>>= v0[v36]
            end
        end
        return v1,v2,v3,v19,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 39
# arguments: ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_stored#2667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2672 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #G_H#2593, #G_L#2590, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #push_pull_condition#2672, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c13022e0e63a4495a9592737bb3c6b7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v5,v2,v6,v7,v8,v9,v10,v11,v0,v12,v4,v13,v14,v3,v15,v16,v17,v18,v23,v19,v20
    end
end)

# block kernel 40
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#4436 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.ShortCircuitScalar{Inf, Float64}()
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_bcfd068080224eeb98813f26aa0462d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= Inf
        for v39 = 1:v23
            v21 .= Inf
            for v40 = 1:v22
                v21[] <<min>>= (v0[Finch.follow(v40)] + v1[v40,v39])
            end
            if !isequal(v21[],Inf)
                v20[v39] <<min>>= v21[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v20,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 41
# arguments: #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_afc17c6147684e4db931f1e008162d1a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v20 .= Inf
        for v38 = 1:v21
            if !isequal(v0[v38],Inf)
                for v39 = 1:v23
                    if !isequal((v0[v38] + v1[v39,v38]),Inf)
                        v20[v39] <<min>>= (v0[v38] + v1[v39,v38])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v13,v1,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 42
# arguments: #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2606 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_47c0aed2e62641c2bb2acd6a96d1dd43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v39)
        v20 .= Inf
        for v40 = 1:v23
            if !isequal(ifelse(Finch.and(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),!isequal(min(v0[v40],v3[v40]),v3[v40])),v0[v40],Inf),Inf)
                v20[v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),!isequal(min(v0[v40],v3[v40]),v3[v40])),v0[v40],Inf)
            end
        end
        for v41 = 1:v23
            v3[v41] <<min>>= v0[v41]
        end
        v21 .= 0
        for v42 = 1:v39
            v21[] += !isequal(v20[v42],Inf)
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20,v0,v15,v16,v17,v22,v18,v2,v1,v19,v3
    end
end)

# block kernel 43
# arguments: ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2617 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2630 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2630, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
        v26 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_99cb5922ab464e6b8442e459f2953bb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v26,v40)
        v21 .= false
        for v42 = 1:v23
            if !isequal(!isequal(v0[v42],v1[v42]),false)
                v21[v42] <<Finch.initwrite(false)>>= !isequal(v0[v42],v1[v42])
            end
        end
        for v43 = 1:v40
            if v21[v43]
                v0[v43] := v1[v43]
            end
        end
        v22 .= false
        for v44 = 1:v40
            if !isequal(v21[v44],false)
                for v45 = 1:v26
                    if !isequal(Finch.and(v21[v44],v2[v45,v44]),false)
                        v22[v45] |= Finch.and(v21[v44],v2[v45,v44])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v6,v7,v8,v9,v10,v2,v11,v1,v12,v13,v14,v22,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 44
# arguments: ##active_result#2630_stored#2674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_stored#2675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2630 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2630, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #push_pull_condition#2680, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f78fec889db946ec8dacc27d9d983851(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v24 .= 0.0
        v24[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v25 .= 0.0
        v25[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= (v24[] <= v25[])
        return v6,v7,v3,v8,v9,v10,v11,v12,v1,v13,v5,v14,v15,v16,v4,v17,v18,v19,v20,v21,v26,v22,v23
    end
end)

# block kernel 45
# arguments: #active_result#2630 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#4768 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##D_reached#2585_new#2627, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2630, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.ShortCircuitScalar{Inf, Float64}()
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_0f6b8186837946b89ec65087278fde80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= Inf
        for v43 = 1:v24
            if !isequal(v0[v43],false)
                v23 .= Inf
                for v44 = 1:v25
                    v23[] <<min>>= (ifelse(v0[v43],0,Inf) + v1[Finch.follow(v44)] + v2[v44,v43])
                end
                if !isequal(v23[],Inf)
                    v22[v43] <<min>>= v23[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v22,v8,v9,v10,v2,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 46
# arguments: #active_result#2630 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##D_reached#2585_new#2627, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2630, #bucket#2604, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_2ea6dfc14b2d417dbc5192ab045825cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= Inf
        for v42 = 1:v24
            if !isequal(v1[v42],Inf)
                for v43 = 1:v23
                    if !isequal((ifelse(v0[Finch.follow(v43)],0,Inf) + v1[v42] + v2[v43,v42]),Inf)
                        v22[v43] <<min>>= (ifelse(v0[Finch.follow(v43)],0,Inf) + v1[v42] + v2[v43,v42])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v22,v8,v9,v10,v11,v12,v13,v14,v15,v2,v0,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 47
# arguments: #active_result#2630 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2585_new#2627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#2585_merged#2628 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#2606 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2616, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2609, #delta#2582, #hi#2608, #lo#2607, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = 1
        v44 = 1
        v45 = 1
    Finch.@finch_kernel function kernel_273b2f8d6ed64cd18f9cdddbf3b6defb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v44,v45)
        v22 .= Inf
        for v46 = 1:v26
            if !isequal(ifelse(v0[v46],v1[v46],v2[v46]),Inf)
                v22[v46] <<Finch.initwrite(Inf)>>= ifelse(v0[v46],v1[v46],v2[v46])
            end
        end
        v23 .= Inf
        for v47 = 1:v44
            if !isequal(ifelse(Finch.and(Finch.and((v22[v47] >= v3[]),(v22[v47] < v4[])),!isequal(min(v22[v47],v5[v47]),v5[v47])),v22[v47],Inf),Inf)
                v23[v47] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v22[v47] >= v3[]),(v22[v47] < v4[])),!isequal(min(v22[v47],v5[v47]),v5[v47])),v22[v47],Inf)
            end
        end
        for v48 = 1:v44
            v5[v48] <<min>>= v22[v48]
        end
        v24 .= 0
        for v49 = 1:v45
            v24[] += !isequal(v23[v49],Inf)
        end
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= (v24[] > 0)
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v22,v17,v18,v19,v25,v20,v4,v3,v21,v5
    end
end)

# block kernel 48
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#2607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2608 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#2619 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#2635 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2635, #bucket#2604, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v23 = 1
        v25 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_ee59d4dd743b4272bb0dd01586038d77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v38)
        v19 .= Inf
        for v40 = 1:v22
            if !isequal(ifelse(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),v0[v40],Inf),Inf)
                v19[v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),v0[v40],Inf)
            end
        end
        v20 .= false
        for v41 = 1:v23
            if !isequal(!isequal(v3[v41],v19[v41]),false)
                v20[v41] <<Finch.initwrite(false)>>= !isequal(v3[v41],v19[v41])
            end
        end
        for v42 = 1:v38
            if v20[v42]
                v3[v42] := v19[v42]
            end
        end
        v21 .= false
        for v43 = 1:v38
            if !isequal(v20[v43],false)
                for v44 = 1:v25
                    if !isequal(Finch.and(v20[v43],v4[v44,v43]),false)
                        v21[v44] |= Finch.and(v20[v43],v4[v44,v43])
                    end
                end
            end
        end
        return v5,v6,v7,v3,v8,v4,v9,v10,v11,v12,v19,v13,v14,v15,v21,v16,v17,v18,v0
    end
end)

# block kernel 49
# arguments: ##active_result#2635_stored#2682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2584_stored#2683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#2635 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_frontier#2584, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2635, #bucket#2604, #delta#2582, #push_pull_condition#2688, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6b1654e175eb40eb87a6e14a5e085c50(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v3,v6,v7,v8,v1,v9,v5,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v23,v19,v20
    end
end)

# block kernel 50
# arguments: #active_result#2635 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2632 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#5046 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2618, ##D_reached#2585_new#2632, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2635, #bucket#2604, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_248664d521f24cd1b9e29b426772c267(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= Inf
        for v39 = 1:v21
            if !isequal(v0[v39],false)
                v20 .= Inf
                for v40 = 1:v22
                    v20[] <<min>>= (ifelse(v0[v39],0,Inf) + v1[Finch.follow(v40)] + v2[v40,v39])
                end
                if !isequal(v20[],Inf)
                    v19[v39] <<min>>= v20[]
                end
            end
        end
        return v3,v4,v5,v6,v19,v2,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #active_result#2635 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#2584 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#2585_new#2632 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2618, ##D_reached#2585_new#2632, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #active_result#2635, #bucket#2604, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_cfb86a4af1d647a5b668213935b3cfcc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= Inf
        for v38 = 1:v21
            if !isequal(v1[v38],Inf)
                for v39 = 1:v20
                    if !isequal((ifelse(v0[Finch.follow(v39)],0,Inf) + v1[v38] + v2[v39,v38]),Inf)
                        v19[v39] <<min>>= (ifelse(v0[Finch.follow(v39)],0,Inf) + v1[v38] + v2[v39,v38])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v19,v7,v8,v9,v10,v11,v12,v13,v2,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 52
# arguments: #active_result#2635 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#2585_new#2632 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#2585 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#2604 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2583 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#2593_T#2681_stored#2684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2666_stored#2668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2590_T#2673_stored#2676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2584_prev#2618 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#2593_T#2681 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2593_nonfill#2634 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#2593_stored#2685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2590_T#2666 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2590_nonfill#2629 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2590_stored#2669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2593 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2590 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2585_merged#2633 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#2605 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#2593_T#2681_stored#2684, ###G_L#2590_T#2666_stored#2668, ###G_L#2590_T#2673_stored#2676, ##D_frontier#2584_prev#2618, ##G_H#2593_T#2681, ##G_H#2593_nonfill#2634, ##G_H#2593_stored#2685, ##G_L#2590_T#2666, ##G_L#2590_nonfill#2629, ##G_L#2590_stored#2669, #D_reached#2585, #G_H#2593, #G_L#2590, #bucket#2604, #condition#2610, #delta#2582, #start#2583, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v25 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_e7eb77f010cd4832aca9a9a82225e3ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v25,v39)
        v19 .= Inf
        for v40 = 1:v22
            if !isequal(ifelse(v0[v40],v1[v40],v2[v40]),Inf)
                v19[v40] <<Finch.initwrite(Inf)>>= ifelse(v0[v40],v1[v40],v2[v40])
            end
        end
        for v41 = 1:v39
            v3[v41] <<min>>= v19[v41]
        end
        v4[] += 1
        v20 .= 0
        for v42 = 1:v25
            v20[] += Finch.and((v3[v42] >= (v5[] + (v4[] * v6[]))),!isequal(v3[v42],Inf))
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19,v17,v18,v4,v21,v6,v5,v3
    end
end)

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2716 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#2716, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_dab0c923f15f4b8f87026ae67ddabed0(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 54
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2714 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2714, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c987aaa044af493e99ca7c162f97cc83(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 55
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#2620, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_94e82fecc6c4484f8443c25f1370cff8(v0,v1,v2,v3,v4,v6,v8)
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
        return v2,v0,v1
    end
end)

# block kernel 56
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#2709 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#2710 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#2620, #init_arg#2709, #init_arg#2710, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b6ae3709ea624677be370e4b790e4f52(v0,v1,v2,v3,v4)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v3,v4,v2,v0
    end
end)

# block kernel 57
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2689_staged#5274 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#2620, #G_T#2689, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = 1
        v6 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_5e96e50ac1d04914a04356c2261cc0e5(v0,v1,v2,v3,v4,v5,v6,v11,v12)
        v4 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                if !isequal(v0[v14,v13],Inf)
                    v4[v13,v14] <<Finch.initwrite(Inf)>>= v0[v14,v13]
                end
            end
        end
        v3 .= Inf
        for v15 = 1:v11
            for v16 = 1:v12
                if !isequal(v4[v16,v15],Inf)
                    v3[v16,v15] <<Finch.initwrite(Inf)>>= v4[v16,v15]
                end
            end
        end
        return v1,v3,v2,v0
    end
end)

# block kernel 58
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#2713 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #G_T#2689, #G_stored#2692, #init_arg#2713, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d32883e2a3c94a4a985a33681a7cfb5d(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v6,v0,v5
    end
end)

# block kernel 59
# arguments: ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #G_T#2689, #G_stored#2692, #changed#2711, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7dce2cfc3b77444992d8c06c32b0ecc4(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v6,v4,v5
    end
end)

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2621 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #D_prev#2712, #G_T#2689, #G_stored#2692, #active#2621, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5f34b389f88d43f383b878db7dbdf514(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v6 .= Inf
        for v16 = 1:v8
            v6[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v7 .= Inf
        for v17 = 1:v9
            if !isequal(ifelse(!isequal(v1[v17],v0[v17]),v0[v17],Inf),Inf)
                v7[v17] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v1[v17],v0[v17]),v0[v17],Inf)
            end
        end
        for v18 = 1:v15
            if !isequal(v7[v18],Inf)
                v1[v18] := v0[v18]
            end
        end
        return v2,v1,v6,v3,v4,v7,v0,v5
    end
end)

# block kernel 61
# arguments: #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2621_stored#2690 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#2621 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#2693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2695 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #D_prev#2712, #G_T#2689, #G_stored#2692, #active#2621, #push_pull_condition#2695, D, G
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5924e495cb804d7d90a6549ab99256ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v9[] <= v10[])
        return v2,v5,v6,v0,v4,v7,v11,v8,v3
    end
end)

# block kernel 62
# arguments: #active#2621 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#5396 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #D_prev#2712, #G_T#2689, #G_stored#2692, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.ShortCircuitScalar{Inf, Float64}()
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_0b9282d7523a4b84bb71c6dd93413d01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= Inf
        for v19 = 1:v11
            v9 .= Inf
            for v20 = 1:v10
                v9[] <<min>>= (v0[Finch.follow(v20)] + v1[v20,v19])
            end
            v8[v19] <<min>>= v9[]
        end
        return v2,v3,v4,v1,v5,v6,v8,v7
    end
end)

# block kernel 63
# arguments: #active#2621 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #D_prev#2712, #G_T#2689, #G_stored#2692, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_b9888b2f3a5343b3a6444ee6a2cf20b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        v8 .= Inf
        for v18 = 1:v9
            if !isequal(v0[v18],Inf)
                for v19 = 1:v11
                    v8[v19] <<min>>= (v0[v18] + v1[v19,v18])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#2712 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#2689_stored#2691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2620 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#2689 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2689_stored#2691, #D_prev#2620, #G_T#2689, #G_stored#2692, #changed#2711, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_2395aeac0e594ac4957be095ce194e3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v17 = 1:v10
            v0[v17] <<min>>= v1[v17]
        end
        v8 .= false
        for v18 = 1:v9
            v8[] |= !isequal(v0[v18],v2[v18])
        end
        return v3,v4,v5,v6,v8,v0,v7
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, fill(Bool(true), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))
glam_alloc_10(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1)))
glam_alloc_11(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_11 = glam_pool(typeof(glam_alloc_11(1)))

function sssp(G, source)
    local _init_arg_2580, D, _ok_2612, _condition_2613, _total_2586, _count_2587, _delta_2582, _start_2583, _ok_2596, _condition_2611, _bucket_2597, _remaining_2598, _condition_2603, __G_T_2643_found_2696, _G_T_2643, _init_arg_2697, _init_arg_2698, __G_T_2643_staged_2840, _G_stored_2646, __G_T_2643_stored_2645, _G_nonfill_2624, __G_T_2650_stored_2653, _lo_2600, _hi_2601, _D_frontier_2584, _count_2599, _condition_2602, __D_frontier_2584_prev_2614, __D_frontier_2584_stored_2644, _push_pull_cost_2647, _push_pull_cost_2648, _push_pull_condition_2649, _D_reached_2585, _short_circuit_3052, _active_2615, _active_result_2625, __active_result_2625_stored_2651, __D_frontier_2584_stored_2652, _push_pull_cost_2655, _push_pull_cost_2656, _push_pull_condition_2657, __D_reached_2585_new_2622, _short_circuit_3289, __D_reached_2585_merged_2623, _G_L_2590, _G_H_2593, _bucket_2604, _remaining_2605, _condition_2610, _lo_2607, _hi_2608, _count_2606, _condition_2609, __D_frontier_2584_prev_2616, ___G_L_2590_T_2658_found_2699, __G_L_2590_T_2658, _init_arg_2700, _init_arg_2701, ___G_L_2590_T_2658_staged_3586, __G_L_2590_stored_2662, __G_L_2590_nonfill_2638, ___G_L_2590_T_2658_stored_2661, _active_2617, _active_result_2639, __active_result_2639_stored_2659, __D_frontier_2584_stored_2660, _push_pull_cost_2663, _push_pull_cost_2664, _push_pull_condition_2665, __D_reached_2585_new_2636, _short_circuit_3782, __D_reached_2585_merged_2637, __D_frontier_2584_prev_2618, ___G_L_2590_T_2666_found_2702, __G_L_2590_T_2666, _init_arg_2703, _init_arg_2704, ___G_L_2590_T_2666_staged_3973, __G_L_2590_stored_2669, ___G_H_2593_T_2681_found_2705, __G_H_2593_T_2681, _init_arg_2706, _init_arg_2707, ___G_H_2593_T_2681_staged_4046, __G_H_2593_stored_2685, ___G_L_2590_T_2666_stored_2668, __G_H_2593_nonfill_2634, ___G_H_2593_T_2681_stored_2684, __G_L_2590_nonfill_2629, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_stored_2667, _push_pull_cost_2670, _push_pull_cost_2671, _push_pull_condition_2672, _short_circuit_4436, _active_result_2630, __active_result_2630_stored_2674, __D_frontier_2584_stored_2675, _push_pull_cost_2678, _push_pull_cost_2679, _push_pull_condition_2680, __D_reached_2585_new_2627, _short_circuit_4768, __D_reached_2585_merged_2628, _active_2619, _active_result_2635, __active_result_2635_stored_2682, __D_frontier_2584_stored_2683, _push_pull_cost_2686, _push_pull_cost_2687, _push_pull_condition_2688, __D_reached_2585_new_2632, _short_circuit_5046, __D_reached_2585_merged_2633, _init_arg_2716, _changed_2714, _D_prev_2620, D_new, __G_T_2689_found_2708, _G_T_2689, _init_arg_2709, _init_arg_2710, __G_T_2689_staged_5274, _G_stored_2692, __G_T_2689_stored_2691, _init_arg_2713, _changed_2711, _D_prev_2712, _active_2621, __active_2621_stored_2690, _push_pull_cost_2693, _push_pull_cost_2694, _push_pull_condition_2695, _short_circuit_5396
    glam_args = (G, source, )
    _init_arg_2580 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_2580, G, source, ) = kernel_0f70cd48c1f2457f8d56a143ca61d4e2(G, source, _init_arg_2580)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_2580[]))), Int(_init_arg_2580[])))
    _init_arg_2580 = glam_release!(_init_arg_2580, glam_args)
    _ok_2612 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2613, D, G, ) = kernel_f21c4793a8b640e383258660b004ef78(D, source, G, _ok_2612, _condition_2613, finch_size(G, 0), finch_size(G, 1))
    _ok_2612 = glam_release!(_ok_2612, glam_args)
    if _condition_2613[]
        _condition_2613 = glam_release!(_condition_2613, glam_args)
        _total_2586 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2587 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_2582 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_2583 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_2596 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_2611 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_2611, _delta_2582, _start_2583, D, G, ) = kernel_c99ccd189110441f8435ee886c9fdbf7(G, D, _total_2586, _count_2587, _delta_2582, _start_2583, _ok_2596, _condition_2611, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_2587 = glam_release!(_count_2587, glam_args)
        _ok_2596 = glam_release!(_ok_2596, glam_args)
        _total_2586 = glam_release!(_total_2586, glam_args)
        if _condition_2611[]
            _condition_2611 = glam_release!(_condition_2611, glam_args)
            _bucket_2597 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_2598 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_2597, _condition_2603, _delta_2582, _start_2583, D, G, ) = kernel_ef30b3b399bc471ba7608171dc092be9(_delta_2582, _start_2583, D, G, _bucket_2597, _remaining_2598, _condition_2603)
            _remaining_2598 = glam_release!(_remaining_2598, glam_args)
            __G_T_2643_found_2696 = glam_has_transpose(G, (1, 0,))
            if __G_T_2643_found_2696[]
                __G_T_2643_found_2696 = glam_release!(__G_T_2643_found_2696, glam_args)
                _G_T_2643 = glam_transpose(G, (1, 0,))
            else
                __G_T_2643_found_2696 = glam_release!(__G_T_2643_found_2696, glam_args)
                _init_arg_2697 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _init_arg_2698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_bucket_2597, _condition_2603, _delta_2582, _init_arg_2697, _init_arg_2698, _start_2583, D, G, ) = kernel_4a29e29d39f54249a0b6d0966d32f2a9(G, _bucket_2597, _condition_2603, _delta_2582, _start_2583, D, _init_arg_2697, _init_arg_2698)
                _init_arg_2697 = glam_release!(_init_arg_2697, glam_args)
                _init_arg_2698 = glam_release!(_init_arg_2698, glam_args)
                _G_T_2643 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_2643_staged_2840 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_2643, _bucket_2597, _condition_2603, _delta_2582, _start_2583, D, G, ) = kernel_e3c6a37bfe234447bad6acf69c65008f(G, _bucket_2597, _condition_2603, _delta_2582, _start_2583, D, _G_T_2643, __G_T_2643_staged_2840, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2643_staged_2840, 0), finch_size(__G_T_2643_staged_2840, 1))
                __G_T_2643_staged_2840 = glam_release!(__G_T_2643_staged_2840, glam_args)
            end
            _G_stored_2646 = glam_dimension_size(G, 1)
            __G_T_2643_stored_2645 = glam_dimension_size(_G_T_2643, 1)
            _G_nonfill_2624 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_2643_stored_2645, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _condition_2603, _delta_2582, _start_2583, D, G, ) = kernel_cedcaa4ecd2645689ca12732ecbf1318(G, __G_T_2643_stored_2645, _G_T_2643, _G_stored_2646, _bucket_2597, _condition_2603, _delta_2582, _start_2583, D, _G_nonfill_2624, finch_size(G, 0), finch_size(G, 1))
            __G_T_2650_stored_2653 = glam_dimension_size(_G_T_2643, 1)
            while _condition_2603[]
                _condition_2603 = glam_release!(_condition_2603, glam_args)
                _lo_2600 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2601 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_2599 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _condition_2602, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_0bd7d31b92474a8fabd5bb5c376b4551(_start_2583, _bucket_2597, _delta_2582, D, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, G, _lo_2600, _hi_2601, _D_frontier_2584, _count_2599, _condition_2602, finch_size(D, 0), finch_size(_D_frontier_2584, 0))
                _count_2599 = glam_release!(_count_2599, glam_args)
                while _condition_2602[]
                    _condition_2602 = glam_release!(_condition_2602, glam_args)
                    __D_frontier_2584_prev_2614 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2584, 0), ))
                    (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_f7d870d92f854136868e837934ffa91a(_D_frontier_2584, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, __D_frontier_2584_prev_2614, finch_size(_D_frontier_2584, 0))
                    __D_frontier_2584_stored_2644 = glam_dimension_size(_D_frontier_2584, 0)
                    _push_pull_cost_2647 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2648 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _push_pull_condition_2649, _start_2583, D, G, ) = kernel_a2ebc47a11a44575a86788b76c240263(_G_T_2643, __D_frontier_2584_stored_2644, __G_T_2643_stored_2645, G, _G_stored_2646, __D_frontier_2584_prev_2614, __G_T_2650_stored_2653, _D_frontier_2584, _G_nonfill_2624, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, _push_pull_cost_2647, _push_pull_cost_2648, _push_pull_condition_2649)
                    __D_frontier_2584_stored_2644 = glam_release!(__D_frontier_2584_stored_2644, glam_args)
                    _push_pull_cost_2647 = glam_release!(_push_pull_cost_2647, glam_args)
                    _push_pull_cost_2648 = glam_release!(_push_pull_cost_2648, glam_args)
                    if _push_pull_condition_2649[]
                        _push_pull_condition_2649 = glam_release!(_push_pull_condition_2649, glam_args)
                        _D_reached_2585 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_T_2643, 0), ))
                        _short_circuit_3052 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_d2a735b2fa704e5a9ad30892c1cb76ae(_D_frontier_2584, _G_T_2643, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, _D_reached_2585, _short_circuit_3052, finch_size(_D_frontier_2584, 0), finch_size(_G_T_2643, 0))
                        _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                        _short_circuit_3052 = glam_release!(_short_circuit_3052, glam_args)
                    else
                        _push_pull_condition_2649 = glam_release!(_push_pull_condition_2649, glam_args)
                        _D_reached_2585 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                        (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_afeebd296fd743709ab8f4f9054fbbba(_D_frontier_2584, G, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, _D_reached_2585, finch_size(_D_frontier_2584, 0), finch_size(G, 1))
                        _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                    end
                    _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_2585, 0), ))
                    _count_2599 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _condition_2602, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_37200fc1ea54499c8277cad7d8eabe83(_D_reached_2585, _lo_2600, _hi_2601, D, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _start_2583, G, _D_frontier_2584, _count_2599, _condition_2602, finch_size(_D_reached_2585, 0), finch_size(_D_frontier_2584, 0))
                    _count_2599 = glam_release!(_count_2599, glam_args)
                    while _condition_2602[]
                        _condition_2602 = glam_release!(_condition_2602, glam_args)
                        _active_2615 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2584_prev_2614, 0), ))
                        _active_result_2625 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_G_nonfill_2624, 1), ))
                        (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _active_result_2625, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_7ee39981cadc463182a323311013088b(__D_frontier_2584_prev_2614, _D_frontier_2584, _G_nonfill_2624, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_T_2643, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, _active_2615, _active_result_2625, finch_size(__D_frontier_2584_prev_2614, 0), finch_size(_G_nonfill_2624, 1), finch_size(_active_2615, 0))
                        _active_2615 = glam_release!(_active_2615, glam_args)
                        __active_result_2625_stored_2651 = glam_dimension_size(_active_result_2625, 0)
                        __D_frontier_2584_stored_2652 = glam_dimension_size(_D_frontier_2584, 0)
                        _push_pull_cost_2655 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2656 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2657 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _active_result_2625, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _push_pull_condition_2657, _start_2583, D, G, ) = kernel_371810b0eea545489e44cf98ee80cfc3(__active_result_2625_stored_2651, _G_T_2643, __D_frontier_2584_stored_2652, __G_T_2650_stored_2653, G, _G_stored_2646, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, _D_frontier_2584, _D_reached_2585, _G_nonfill_2624, _active_result_2625, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, _push_pull_cost_2655, _push_pull_cost_2656, _push_pull_condition_2657)
                        __D_frontier_2584_stored_2652 = glam_release!(__D_frontier_2584_stored_2652, glam_args)
                        __active_result_2625_stored_2651 = glam_release!(__active_result_2625_stored_2651, glam_args)
                        _push_pull_cost_2655 = glam_release!(_push_pull_cost_2655, glam_args)
                        _push_pull_cost_2656 = glam_release!(_push_pull_cost_2656, glam_args)
                        if _push_pull_condition_2657[]
                            _push_pull_condition_2657 = glam_release!(_push_pull_condition_2657, glam_args)
                            __D_reached_2585_new_2622 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2625, 0), ))
                            _short_circuit_3289 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_2584_prev_2614, __D_reached_2585_new_2622, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _active_result_2625, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_bd487a854c794d1c8cf479624003cd01(_active_result_2625, _D_frontier_2584, _G_T_2643, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, __D_reached_2585_new_2622, _short_circuit_3289, finch_size(_active_result_2625, 0), finch_size(_D_frontier_2584, 0))
                            _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                            _short_circuit_3289 = glam_release!(_short_circuit_3289, glam_args)
                        else
                            _push_pull_condition_2657 = glam_release!(_push_pull_condition_2657, glam_args)
                            __D_reached_2585_new_2622 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2625, 0), ))
                            (__D_frontier_2584_prev_2614, __D_reached_2585_new_2622, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _active_result_2625, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_dd68cfda6fa04dd8b12f6590c726b203(_active_result_2625, _D_frontier_2584, G, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, __D_reached_2585_new_2622, finch_size(_active_result_2625, 0), finch_size(_D_frontier_2584, 0))
                            _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                        end
                        __D_reached_2585_merged_2623 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2625, 0), ))
                        _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2625, 0), ))
                        _count_2599 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2585, glam_args)
                        (__D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _D_frontier_2584, _D_reached_2585, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _condition_2602, _delta_2582, _hi_2601, _lo_2600, _start_2583, D, G, ) = kernel_55e3636aea7645cd8fd864243e82ec27(_active_result_2625, __D_reached_2585_new_2622, _D_reached_2585, _lo_2600, _hi_2601, D, __D_frontier_2584_prev_2614, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _delta_2582, _start_2583, G, __D_reached_2585_merged_2623, _D_frontier_2584, _count_2599, _condition_2602, finch_size(_active_result_2625, 0), finch_size(__D_reached_2585_merged_2623, 0), finch_size(_D_frontier_2584, 0))
                        __D_reached_2585_new_2622 = glam_release!(__D_reached_2585_new_2622, glam_args)
                        _active_result_2625 = glam_release!(_active_result_2625, glam_args)
                        _count_2599 = glam_release!(_count_2599, glam_args)
                    end
                    _condition_2602 = glam_release!(_condition_2602, glam_args)
                    break
                end
                _condition_2602 = glam_release!(_condition_2602, glam_args)
                _remaining_2598 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, _bucket_2597, _condition_2603, _delta_2582, _start_2583, D, G, ) = kernel_ae2d83b4a1a740c5af655101ab0d0c28(_bucket_2597, D, _start_2583, _delta_2582, __G_T_2643_stored_2645, __G_T_2650_stored_2653, _G_T_2643, _G_nonfill_2624, _G_stored_2646, G, _remaining_2598, _condition_2603, finch_size(D, 0))
                _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                _hi_2601 = glam_release!(_hi_2601, glam_args)
                _lo_2600 = glam_release!(_lo_2600, glam_args)
                _remaining_2598 = glam_release!(_remaining_2598, glam_args)
            end
            _condition_2603 = glam_release!(_condition_2603, glam_args)
            __G_T_2643_stored_2645 = glam_release!(__G_T_2643_stored_2645, glam_args)
            __G_T_2650_stored_2653 = glam_release!(__G_T_2650_stored_2653, glam_args)
            _G_T_2643 = glam_release!(_G_T_2643, glam_args)
            _G_nonfill_2624 = glam_release!(_G_nonfill_2624, glam_args)
            _G_stored_2646 = glam_release!(_G_stored_2646, glam_args)
            _bucket_2597 = glam_release!(_bucket_2597, glam_args)
            _delta_2582 = glam_release!(_delta_2582, glam_args)
            _start_2583 = glam_release!(_start_2583, glam_args)
        else
            _condition_2611 = glam_release!(_condition_2611, glam_args)
            _G_L_2590 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_2593 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_2604 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_2605 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_2610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_3a0534b99b524395ad60397b369c8cfd(_delta_2582, G, _start_2583, D, _G_L_2590, _G_H_2593, _bucket_2604, _remaining_2605, _condition_2610, finch_size(G, 0), finch_size(G, 1))
            _remaining_2605 = glam_release!(_remaining_2605, glam_args)
            while _condition_2610[]
                _condition_2610 = glam_release!(_condition_2610, glam_args)
                _lo_2607 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2608 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_2606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_2584, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_cf71e88382434700a88cf067710fd4c5(_start_2583, _bucket_2604, _delta_2582, D, _G_H_2593, _G_L_2590, _lo_2607, _hi_2608, _D_frontier_2584, _count_2606, _condition_2609, finch_size(D, 0), finch_size(_D_frontier_2584, 0))
                _count_2606 = glam_release!(_count_2606, glam_args)
                while _condition_2609[]
                    _condition_2609 = glam_release!(_condition_2609, glam_args)
                    __D_frontier_2584_prev_2616 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2584, 0), ))
                    _D_reached_2585 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2584, 0), ))
                    _count_2606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_2584_prev_2616, _D_frontier_2584 = _D_frontier_2584, __D_frontier_2584_prev_2616
                    (__D_frontier_2584_prev_2616, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_591d0adaf82c467b84641bdaa195228b(_D_frontier_2584, _G_L_2590, _lo_2607, _hi_2608, D, _G_H_2593, _bucket_2604, _delta_2582, _start_2583, __D_frontier_2584_prev_2616, _D_reached_2585, _count_2606, _condition_2609, finch_size(_D_frontier_2584, 0), finch_size(_G_L_2590, 1), finch_size(__D_frontier_2584_prev_2616, 0), finch_size(_D_reached_2585, 0))
                    _count_2606 = glam_release!(_count_2606, glam_args)
                    ___G_L_2590_T_2658_found_2699 = glam_has_transpose(_G_L_2590, (1, 0,))
                    if ___G_L_2590_T_2658_found_2699[]
                        ___G_L_2590_T_2658_found_2699 = glam_release!(___G_L_2590_T_2658_found_2699, glam_args)
                        __G_L_2590_T_2658 = glam_transpose(_G_L_2590, (1, 0,))
                    else
                        ___G_L_2590_T_2658_found_2699 = glam_release!(___G_L_2590_T_2658_found_2699, glam_args)
                        _init_arg_2700 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _init_arg_2701 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__D_frontier_2584_prev_2616, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _init_arg_2700, _init_arg_2701, _lo_2607, _start_2583, D, ) = kernel_d0ede00b221846bab3b77a19a44dd76f(_G_L_2590, __D_frontier_2584_prev_2616, _D_frontier_2584, _D_reached_2585, _G_H_2593, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _init_arg_2700, _init_arg_2701)
                        _init_arg_2700 = glam_release!(_init_arg_2700, glam_args)
                        _init_arg_2701 = glam_release!(_init_arg_2701, glam_args)
                        __G_L_2590_T_2658 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_2590, 1), finch_size(_G_L_2590, 0), ))
                        ___G_L_2590_T_2658_staged_3586 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2590, 1), finch_size(_G_L_2590, 0), ))
                        (__D_frontier_2584_prev_2616, __G_L_2590_T_2658, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_8667c02fec32461c9794f10d41b2f66d(_G_L_2590, __D_frontier_2584_prev_2616, _D_frontier_2584, _D_reached_2585, _G_H_2593, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __G_L_2590_T_2658, ___G_L_2590_T_2658_staged_3586, finch_size(_G_L_2590, 0), finch_size(_G_L_2590, 1), finch_size(___G_L_2590_T_2658_staged_3586, 0), finch_size(___G_L_2590_T_2658_staged_3586, 1))
                        ___G_L_2590_T_2658_staged_3586 = glam_release!(___G_L_2590_T_2658_staged_3586, glam_args)
                    end
                    __G_L_2590_stored_2662 = glam_dimension_size(_G_L_2590, 1)
                    __G_L_2590_nonfill_2638 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_2590, 0), finch_size(_G_L_2590, 1), ))
                    (__D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_6dcb43307ed4472f9d7519e66dd8d56d(_G_L_2590, __D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_stored_2662, _D_frontier_2584, _D_reached_2585, _G_H_2593, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __G_L_2590_nonfill_2638, finch_size(_G_L_2590, 0), finch_size(_G_L_2590, 1))
                    ___G_L_2590_T_2658_stored_2661 = glam_dimension_size(__G_L_2590_T_2658, 1)
                    while _condition_2609[]
                        _condition_2609 = glam_release!(_condition_2609, glam_args)
                        _active_2617 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2584_prev_2616, 0), ))
                        _active_result_2639 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_2590_nonfill_2638, 1), ))
                        (___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2639, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_9724592287304507841984409822d017(__D_frontier_2584_prev_2616, _D_frontier_2584, __G_L_2590_nonfill_2638, ___G_L_2590_T_2658_stored_2661, __G_L_2590_T_2658, __G_L_2590_stored_2662, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _active_2617, _active_result_2639, finch_size(__D_frontier_2584_prev_2616, 0), finch_size(__G_L_2590_nonfill_2638, 1), finch_size(_active_2617, 0))
                        _active_2617 = glam_release!(_active_2617, glam_args)
                        __active_result_2639_stored_2659 = glam_dimension_size(_active_result_2639, 0)
                        __D_frontier_2584_stored_2660 = glam_dimension_size(_D_frontier_2584, 0)
                        _push_pull_cost_2663 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2639, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _push_pull_condition_2665, _start_2583, D, ) = kernel_97d26772bff849bfaacbbfdebad1538e(__active_result_2639_stored_2659, __G_L_2590_T_2658, __D_frontier_2584_stored_2660, ___G_L_2590_T_2658_stored_2661, _G_L_2590, __G_L_2590_stored_2662, __D_frontier_2584_prev_2616, __G_L_2590_nonfill_2638, _D_frontier_2584, _D_reached_2585, _G_H_2593, _active_result_2639, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _push_pull_cost_2663, _push_pull_cost_2664, _push_pull_condition_2665)
                        __D_frontier_2584_stored_2660 = glam_release!(__D_frontier_2584_stored_2660, glam_args)
                        __active_result_2639_stored_2659 = glam_release!(__active_result_2639_stored_2659, glam_args)
                        _push_pull_cost_2663 = glam_release!(_push_pull_cost_2663, glam_args)
                        _push_pull_cost_2664 = glam_release!(_push_pull_cost_2664, glam_args)
                        if _push_pull_condition_2665[]
                            _push_pull_condition_2665 = glam_release!(_push_pull_condition_2665, glam_args)
                            __D_reached_2585_new_2636 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2639, 0), ))
                            _short_circuit_3782 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __D_reached_2585_new_2636, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2639, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_cd444498bf484933a1095ec93945bb36(_active_result_2639, _D_frontier_2584, __G_L_2590_T_2658, ___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __D_reached_2585_new_2636, _short_circuit_3782, finch_size(_active_result_2639, 0), finch_size(_D_frontier_2584, 0))
                            _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                            _short_circuit_3782 = glam_release!(_short_circuit_3782, glam_args)
                        else
                            _push_pull_condition_2665 = glam_release!(_push_pull_condition_2665, glam_args)
                            __D_reached_2585_new_2636 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2639, 0), ))
                            (___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __D_reached_2585_new_2636, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2639, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_57555e40fe244a839edb263cd3b51e80(_active_result_2639, _D_frontier_2584, _G_L_2590, ___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_reached_2585, _G_H_2593, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __D_reached_2585_new_2636, finch_size(_active_result_2639, 0), finch_size(_D_frontier_2584, 0))
                            _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                        end
                        __D_reached_2585_merged_2637 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2639, 0), ))
                        _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2639, 0), ))
                        _count_2606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2585, glam_args)
                        (___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_3769092b0e89484cb74dd2645f2b72b3(_active_result_2639, __D_reached_2585_new_2636, _D_reached_2585, _lo_2607, _hi_2608, D, ___G_L_2590_T_2658_stored_2661, __D_frontier_2584_prev_2616, __G_L_2590_T_2658, __G_L_2590_nonfill_2638, __G_L_2590_stored_2662, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _start_2583, __D_reached_2585_merged_2637, _D_frontier_2584, _count_2606, _condition_2609, finch_size(_active_result_2639, 0), finch_size(__D_reached_2585_merged_2637, 0), finch_size(_D_frontier_2584, 0))
                        __D_reached_2585_new_2636 = glam_release!(__D_reached_2585_new_2636, glam_args)
                        _active_result_2639 = glam_release!(_active_result_2639, glam_args)
                        _count_2606 = glam_release!(_count_2606, glam_args)
                    end
                    _condition_2609 = glam_release!(_condition_2609, glam_args)
                    break
                end
                _condition_2609 = glam_release!(_condition_2609, glam_args)
                _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _D_reached_2585 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _remaining_2605 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_2610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2584_prev_2618, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_ed0a54a123354d92b9993b5a8fd134d1(D, _lo_2607, _hi_2608, _G_H_2593, _bucket_2604, _start_2583, _delta_2582, _G_L_2590, _D_frontier_2584, _D_reached_2585, _remaining_2605, _condition_2610, finch_size(D, 0), finch_size(_G_H_2593, 1), finch_size(_D_frontier_2584, 0), finch_size(_D_reached_2585, 0))
                _hi_2608 = glam_release!(_hi_2608, glam_args)
                _lo_2607 = glam_release!(_lo_2607, glam_args)
                _remaining_2605 = glam_release!(_remaining_2605, glam_args)
                ___G_L_2590_T_2666_found_2702 = glam_has_transpose(_G_L_2590, (1, 0,))
                if ___G_L_2590_T_2666_found_2702[]
                    ___G_L_2590_T_2666_found_2702 = glam_release!(___G_L_2590_T_2666_found_2702, glam_args)
                    __G_L_2590_T_2666 = glam_transpose(_G_L_2590, (1, 0,))
                else
                    ___G_L_2590_T_2666_found_2702 = glam_release!(___G_L_2590_T_2666_found_2702, glam_args)
                    _init_arg_2703 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _init_arg_2704 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_frontier_2584_prev_2618, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _init_arg_2703, _init_arg_2704, _start_2583, D, ) = kernel_949f3d2b8af942e0963031e7db7d8c9c(_G_L_2590, __D_frontier_2584_prev_2618, _D_reached_2585, _G_H_2593, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, _init_arg_2703, _init_arg_2704)
                    _init_arg_2703 = glam_release!(_init_arg_2703, glam_args)
                    _init_arg_2704 = glam_release!(_init_arg_2704, glam_args)
                    __G_L_2590_T_2666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_2590, 1), finch_size(_G_L_2590, 0), ))
                    ___G_L_2590_T_2666_staged_3973 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2590, 1), finch_size(_G_L_2590, 0), ))
                    (__D_frontier_2584_prev_2618, __G_L_2590_T_2666, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_c16208edb79e4b7c91b0f04c11b52033(_G_L_2590, __D_frontier_2584_prev_2618, _D_reached_2585, _G_H_2593, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, __G_L_2590_T_2666, ___G_L_2590_T_2666_staged_3973, finch_size(_G_L_2590, 0), finch_size(_G_L_2590, 1), finch_size(___G_L_2590_T_2666_staged_3973, 0), finch_size(___G_L_2590_T_2666_staged_3973, 1))
                    ___G_L_2590_T_2666_staged_3973 = glam_release!(___G_L_2590_T_2666_staged_3973, glam_args)
                end
                __G_L_2590_stored_2669 = glam_dimension_size(_G_L_2590, 1)
                ___G_H_2593_T_2681_found_2705 = glam_has_transpose(_G_H_2593, (1, 0,))
                if ___G_H_2593_T_2681_found_2705[]
                    ___G_H_2593_T_2681_found_2705 = glam_release!(___G_H_2593_T_2681_found_2705, glam_args)
                    __G_H_2593_T_2681 = glam_transpose(_G_H_2593, (1, 0,))
                else
                    ___G_H_2593_T_2681_found_2705 = glam_release!(___G_H_2593_T_2681_found_2705, glam_args)
                    _init_arg_2706 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _init_arg_2707 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_frontier_2584_prev_2618, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _init_arg_2706, _init_arg_2707, _start_2583, D, ) = kernel_3a63627177604ff1931f12195d72496a(_G_H_2593, __D_frontier_2584_prev_2618, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, _init_arg_2706, _init_arg_2707)
                    _init_arg_2706 = glam_release!(_init_arg_2706, glam_args)
                    _init_arg_2707 = glam_release!(_init_arg_2707, glam_args)
                    __G_H_2593_T_2681 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_2593, 1), finch_size(_G_H_2593, 0), ))
                    ___G_H_2593_T_2681_staged_4046 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_2593, 1), finch_size(_G_H_2593, 0), ))
                    (__D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_d1939ef9dddf4016912e72c3ab573401(_G_H_2593, __D_frontier_2584_prev_2618, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, __G_H_2593_T_2681, ___G_H_2593_T_2681_staged_4046, finch_size(_G_H_2593, 0), finch_size(_G_H_2593, 1), finch_size(___G_H_2593_T_2681_staged_4046, 0), finch_size(___G_H_2593_T_2681_staged_4046, 1))
                    ___G_H_2593_T_2681_staged_4046 = glam_release!(___G_H_2593_T_2681_staged_4046, glam_args)
                end
                __G_H_2593_stored_2685 = glam_dimension_size(_G_H_2593, 1)
                ___G_L_2590_T_2666_stored_2668 = glam_dimension_size(__G_L_2590_T_2666, 1)
                __G_H_2593_nonfill_2634 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_H_2593, 0), finch_size(_G_H_2593, 1), ))
                (___G_L_2590_T_2666_stored_2668, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_6eb9f77e37254675a8567742000d5f18(_G_H_2593, ___G_L_2590_T_2666_stored_2668, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, __G_H_2593_nonfill_2634, finch_size(_G_H_2593, 0), finch_size(_G_H_2593, 1))
                ___G_H_2593_T_2681_stored_2684 = glam_dimension_size(__G_H_2593_T_2681, 1)
                __G_L_2590_nonfill_2629 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_2590, 0), finch_size(_G_L_2590, 1), ))
                (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_3b3419bb24bb498e93c29ba95529faf6(_G_L_2590, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, __G_L_2590_nonfill_2629, finch_size(_G_L_2590, 0), finch_size(_G_L_2590, 1))
                ___G_L_2590_T_2673_stored_2676 = glam_dimension_size(__G_L_2590_T_2666, 1)
                while _condition_2610[]
                    _condition_2610 = glam_release!(_condition_2610, glam_args)
                    _lo_2607 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_2608 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _count_2606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_5e1d6864bdd7410ab10e5cf61d1d7344(_start_2583, _bucket_2604, _delta_2582, D, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _lo_2607, _hi_2608, _D_frontier_2584, _count_2606, _condition_2609, finch_size(D, 0), finch_size(_D_frontier_2584, 0))
                    _count_2606 = glam_release!(_count_2606, glam_args)
                    while _condition_2609[]
                        _condition_2609 = glam_release!(_condition_2609, glam_args)
                        __D_frontier_2584_prev_2616 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_2584, 0), ))
                        (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_faeeb493631d4073b8ef91dc9abfecdd(_D_frontier_2584, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __D_frontier_2584_prev_2616, finch_size(_D_frontier_2584, 0))
                        _D_reached_2585 = glam_release!(_D_reached_2585, glam_args)
                        __D_frontier_2584_stored_2667 = glam_dimension_size(_D_frontier_2584, 0)
                        _push_pull_cost_2670 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2671 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2672 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _push_pull_condition_2672, _start_2583, D, ) = kernel_c13022e0e63a4495a9592737bb3c6b7f(__G_L_2590_T_2666, __D_frontier_2584_stored_2667, ___G_L_2590_T_2666_stored_2668, _G_L_2590, __G_L_2590_stored_2669, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_nonfill_2629, _D_frontier_2584, _G_H_2593, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _push_pull_cost_2670, _push_pull_cost_2671, _push_pull_condition_2672)
                        __D_frontier_2584_stored_2667 = glam_release!(__D_frontier_2584_stored_2667, glam_args)
                        _push_pull_cost_2670 = glam_release!(_push_pull_cost_2670, glam_args)
                        _push_pull_cost_2671 = glam_release!(_push_pull_cost_2671, glam_args)
                        if _push_pull_condition_2672[]
                            _push_pull_condition_2672 = glam_release!(_push_pull_condition_2672, glam_args)
                            _D_reached_2585 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__G_L_2590_T_2666, 0), ))
                            _short_circuit_4436 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_bcfd068080224eeb98813f26aa0462d5(_D_frontier_2584, __G_L_2590_T_2666, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _D_reached_2585, _short_circuit_4436, finch_size(_D_frontier_2584, 0), finch_size(__G_L_2590_T_2666, 0))
                            _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                            _short_circuit_4436 = glam_release!(_short_circuit_4436, glam_args)
                        else
                            _push_pull_condition_2672 = glam_release!(_push_pull_condition_2672, glam_args)
                            _D_reached_2585 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_2590, 1), ))
                            (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_afc17c6147684e4db931f1e008162d1a(_D_frontier_2584, _G_L_2590, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _G_H_2593, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _D_reached_2585, finch_size(_D_frontier_2584, 0), finch_size(_G_L_2590, 1))
                            _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                        end
                        _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_2585, 0), ))
                        _count_2606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_2609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_47c0aed2e62641c2bb2acd6a96d1dd43(_D_reached_2585, _lo_2607, _hi_2608, D, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _start_2583, _D_frontier_2584, _count_2606, _condition_2609, finch_size(_D_reached_2585, 0), finch_size(_D_frontier_2584, 0))
                        _count_2606 = glam_release!(_count_2606, glam_args)
                        while _condition_2609[]
                            _condition_2609 = glam_release!(_condition_2609, glam_args)
                            _active_2617 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2584_prev_2616, 0), ))
                            _active_result_2630 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_2590_nonfill_2629, 1), ))
                            (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2630, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_99cb5922ab464e6b8442e459f2953bb1(__D_frontier_2584_prev_2616, _D_frontier_2584, __G_L_2590_nonfill_2629, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _active_2617, _active_result_2630, finch_size(__D_frontier_2584_prev_2616, 0), finch_size(__G_L_2590_nonfill_2629, 1), finch_size(_active_2617, 0))
                            _active_2617 = glam_release!(_active_2617, glam_args)
                            __active_result_2630_stored_2674 = glam_dimension_size(_active_result_2630, 0)
                            __D_frontier_2584_stored_2675 = glam_dimension_size(_D_frontier_2584, 0)
                            _push_pull_cost_2678 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_2679 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_2680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2630, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _push_pull_condition_2680, _start_2583, D, ) = kernel_f78fec889db946ec8dacc27d9d983851(__active_result_2630_stored_2674, __G_L_2590_T_2666, __D_frontier_2584_stored_2675, ___G_L_2590_T_2673_stored_2676, _G_L_2590, __G_L_2590_stored_2669, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_nonfill_2629, _D_frontier_2584, _D_reached_2585, _G_H_2593, _active_result_2630, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, _push_pull_cost_2678, _push_pull_cost_2679, _push_pull_condition_2680)
                            __D_frontier_2584_stored_2675 = glam_release!(__D_frontier_2584_stored_2675, glam_args)
                            __active_result_2630_stored_2674 = glam_release!(__active_result_2630_stored_2674, glam_args)
                            _push_pull_cost_2678 = glam_release!(_push_pull_cost_2678, glam_args)
                            _push_pull_cost_2679 = glam_release!(_push_pull_cost_2679, glam_args)
                            if _push_pull_condition_2680[]
                                _push_pull_condition_2680 = glam_release!(_push_pull_condition_2680, glam_args)
                                __D_reached_2585_new_2627 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2630, 0), ))
                                _short_circuit_4768 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __D_reached_2585_new_2627, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2630, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_0f6b8186837946b89ec65087278fde80(_active_result_2630, _D_frontier_2584, __G_L_2590_T_2666, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __D_reached_2585_new_2627, _short_circuit_4768, finch_size(_active_result_2630, 0), finch_size(_D_frontier_2584, 0))
                                _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                                _short_circuit_4768 = glam_release!(_short_circuit_4768, glam_args)
                            else
                                _push_pull_condition_2680 = glam_release!(_push_pull_condition_2680, glam_args)
                                __D_reached_2585_new_2627 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2630, 0), ))
                                (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __D_reached_2585_new_2627, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2630, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_2ea6dfc14b2d417dbc5192ab045825cb(_active_result_2630, _D_frontier_2584, _G_L_2590, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _bucket_2604, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, __D_reached_2585_new_2627, finch_size(_active_result_2630, 0), finch_size(_D_frontier_2584, 0))
                                _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                            end
                            __D_reached_2585_merged_2628 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2630, 0), ))
                            _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2630, 0), ))
                            _count_2606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_2609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_2585, glam_args)
                            (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2609, _delta_2582, _hi_2608, _lo_2607, _start_2583, D, ) = kernel_273b2f8d6ed64cd18f9cdddbf3b6defb(_active_result_2630, __D_reached_2585_new_2627, _D_reached_2585, _lo_2607, _hi_2608, D, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2616, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _start_2583, __D_reached_2585_merged_2628, _D_frontier_2584, _count_2606, _condition_2609, finch_size(_active_result_2630, 0), finch_size(__D_reached_2585_merged_2628, 0), finch_size(_D_frontier_2584, 0))
                            __D_reached_2585_new_2627 = glam_release!(__D_reached_2585_new_2627, glam_args)
                            _active_result_2630 = glam_release!(_active_result_2630, glam_args)
                            _count_2606 = glam_release!(_count_2606, glam_args)
                        end
                        _condition_2609 = glam_release!(_condition_2609, glam_args)
                        break
                    end
                    _condition_2609 = glam_release!(_condition_2609, glam_args)
                    _D_frontier_2584 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _active_2619 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
                    _active_result_2635 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_H_2593_nonfill_2634, 1), ))
                    (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2635, _bucket_2604, _delta_2582, _start_2583, D, ) = kernel_ee59d4dd743b4272bb0dd01586038d77(D, _lo_2607, _hi_2608, __D_frontier_2584_prev_2618, __G_H_2593_nonfill_2634, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __G_H_2593_T_2681, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _start_2583, _D_frontier_2584, _active_2619, _active_result_2635, finch_size(D, 0), finch_size(__D_frontier_2584_prev_2618, 0), finch_size(__G_H_2593_nonfill_2634, 1), finch_size(_active_2619, 0))
                    _active_2619 = glam_release!(_active_2619, glam_args)
                    _hi_2608 = glam_release!(_hi_2608, glam_args)
                    _lo_2607 = glam_release!(_lo_2607, glam_args)
                    __active_result_2635_stored_2682 = glam_dimension_size(_active_result_2635, 0)
                    __D_frontier_2584_stored_2683 = glam_dimension_size(_D_frontier_2584, 0)
                    _push_pull_cost_2686 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2687 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2635, _bucket_2604, _delta_2582, _push_pull_condition_2688, _start_2583, D, ) = kernel_6b1654e175eb40eb87a6e14a5e085c50(__active_result_2635_stored_2682, __G_H_2593_T_2681, __D_frontier_2584_stored_2683, ___G_H_2593_T_2681_stored_2684, _G_H_2593, __G_H_2593_stored_2685, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_nonfill_2634, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_frontier_2584, _D_reached_2585, _G_L_2590, _active_result_2635, _bucket_2604, _delta_2582, _start_2583, D, _push_pull_cost_2686, _push_pull_cost_2687, _push_pull_condition_2688)
                    __D_frontier_2584_stored_2683 = glam_release!(__D_frontier_2584_stored_2683, glam_args)
                    __active_result_2635_stored_2682 = glam_release!(__active_result_2635_stored_2682, glam_args)
                    _push_pull_cost_2686 = glam_release!(_push_pull_cost_2686, glam_args)
                    _push_pull_cost_2687 = glam_release!(_push_pull_cost_2687, glam_args)
                    if _push_pull_condition_2688[]
                        _push_pull_condition_2688 = glam_release!(_push_pull_condition_2688, glam_args)
                        __D_reached_2585_new_2632 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2635, 0), ))
                        _short_circuit_5046 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __D_reached_2585_new_2632, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2635, _bucket_2604, _delta_2582, _start_2583, D, ) = kernel_248664d521f24cd1b9e29b426772c267(_active_result_2635, _D_frontier_2584, __G_H_2593_T_2681, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _delta_2582, _start_2583, D, __D_reached_2585_new_2632, _short_circuit_5046, finch_size(_active_result_2635, 0), finch_size(_D_frontier_2584, 0))
                        _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                        _short_circuit_5046 = glam_release!(_short_circuit_5046, glam_args)
                    else
                        _push_pull_condition_2688 = glam_release!(_push_pull_condition_2688, glam_args)
                        __D_reached_2585_new_2632 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2635, 0), ))
                        (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __D_reached_2585_new_2632, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _active_result_2635, _bucket_2604, _delta_2582, _start_2583, D, ) = kernel_cfb86a4af1d647a5b668213935b3cfcc(_active_result_2635, _D_frontier_2584, _G_H_2593, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_L_2590, _bucket_2604, _delta_2582, _start_2583, D, __D_reached_2585_new_2632, finch_size(_active_result_2635, 0), finch_size(_D_frontier_2584, 0))
                        _D_frontier_2584 = glam_release!(_D_frontier_2584, glam_args)
                    end
                    __D_reached_2585_merged_2633 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_2635, 0), ))
                    _remaining_2605 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_2610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_2585, glam_args)
                    (___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _D_reached_2585, _G_H_2593, _G_L_2590, _bucket_2604, _condition_2610, _delta_2582, _start_2583, D, ) = kernel_e7eb77f010cd4832aca9a9a82225e3ae(_active_result_2635, __D_reached_2585_new_2632, _D_reached_2585, D, _bucket_2604, _start_2583, _delta_2582, ___G_H_2593_T_2681_stored_2684, ___G_L_2590_T_2666_stored_2668, ___G_L_2590_T_2673_stored_2676, __D_frontier_2584_prev_2618, __G_H_2593_T_2681, __G_H_2593_nonfill_2634, __G_H_2593_stored_2685, __G_L_2590_T_2666, __G_L_2590_nonfill_2629, __G_L_2590_stored_2669, _G_H_2593, _G_L_2590, __D_reached_2585_merged_2633, _remaining_2605, _condition_2610, finch_size(_active_result_2635, 0), finch_size(D, 0), finch_size(__D_reached_2585_merged_2633, 0))
                    __D_reached_2585_new_2632 = glam_release!(__D_reached_2585_new_2632, glam_args)
                    _active_result_2635 = glam_release!(_active_result_2635, glam_args)
                    _remaining_2605 = glam_release!(_remaining_2605, glam_args)
                end
                _condition_2610 = glam_release!(_condition_2610, glam_args)
                break
            end
            _condition_2610 = glam_release!(_condition_2610, glam_args)
            _G_H_2593 = glam_release!(_G_H_2593, glam_args)
            _G_L_2590 = glam_release!(_G_L_2590, glam_args)
            _bucket_2604 = glam_release!(_bucket_2604, glam_args)
            _delta_2582 = glam_release!(_delta_2582, glam_args)
            _start_2583 = glam_release!(_start_2583, glam_args)
        end
    else
        _condition_2613 = glam_release!(_condition_2613, glam_args)
        _init_arg_2716 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_2716, D, G, ) = kernel_dab0c923f15f4b8f87026ae67ddabed0(D, G, _init_arg_2716)
        _init_arg_2716 = glam_release!(_init_arg_2716, glam_args)
        _changed_2714 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2714, D, G, ) = kernel_c987aaa044af493e99ca7c162f97cc83(D, G, _changed_2714)
        while _changed_2714[]
            _changed_2714 = glam_release!(_changed_2714, glam_args)
            _D_prev_2620 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            (_D_prev_2620, D, G, ) = kernel_94e82fecc6c4484f8443c25f1370cff8(D, G, _D_prev_2620, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            __G_T_2689_found_2708 = glam_has_transpose(G, (1, 0,))
            if __G_T_2689_found_2708[]
                __G_T_2689_found_2708 = glam_release!(__G_T_2689_found_2708, glam_args)
                _G_T_2689 = glam_transpose(G, (1, 0,))
            else
                __G_T_2689_found_2708 = glam_release!(__G_T_2689_found_2708, glam_args)
                _init_arg_2709 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _init_arg_2710 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_D_prev_2620, _init_arg_2709, _init_arg_2710, D, G, ) = kernel_b6ae3709ea624677be370e4b790e4f52(G, _D_prev_2620, D, _init_arg_2709, _init_arg_2710)
                _init_arg_2709 = glam_release!(_init_arg_2709, glam_args)
                _init_arg_2710 = glam_release!(_init_arg_2710, glam_args)
                _G_T_2689 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_2689_staged_5274 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_2620, _G_T_2689, D, G, ) = kernel_5e96e50ac1d04914a04356c2261cc0e5(G, _D_prev_2620, D, _G_T_2689, __G_T_2689_staged_5274, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2689_staged_5274, 0), finch_size(__G_T_2689_staged_5274, 1))
                __G_T_2689_staged_5274 = glam_release!(__G_T_2689_staged_5274, glam_args)
            end
            _G_stored_2692 = glam_dimension_size(G, 1)
            __G_T_2689_stored_2691 = glam_dimension_size(_G_T_2689, 1)
            _init_arg_2713 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_2689_stored_2691, _D_prev_2620, _G_T_2689, _G_stored_2692, _init_arg_2713, D, G, ) = kernel_d32883e2a3c94a4a985a33681a7cfb5d(D, __G_T_2689_stored_2691, _D_prev_2620, _G_T_2689, _G_stored_2692, G, _init_arg_2713)
            _init_arg_2713 = glam_release!(_init_arg_2713, glam_args)
            _changed_2711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_2689_stored_2691, _D_prev_2620, _G_T_2689, _G_stored_2692, _changed_2711, D, G, ) = kernel_7dce2cfc3b77444992d8c06c32b0ecc4(__G_T_2689_stored_2691, _D_prev_2620, _G_T_2689, _G_stored_2692, D, G, _changed_2711)
            while _changed_2711[]
                _changed_2711 = glam_release!(_changed_2711, glam_args)
                _D_prev_2712 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
                _active_2621 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                (__G_T_2689_stored_2691, _D_prev_2620, _D_prev_2712, _G_T_2689, _G_stored_2692, _active_2621, D, G, ) = kernel_5f34b389f88d43f383b878db7dbdf514(D, _D_prev_2620, __G_T_2689_stored_2691, _G_T_2689, _G_stored_2692, G, _D_prev_2712, _active_2621, finch_size(D, 0), finch_size(_D_prev_2620, 0), finch_size(_active_2621, 0))
                __active_2621_stored_2690 = glam_dimension_size(_active_2621, 0)
                _push_pull_cost_2693 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_2694 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2689_stored_2691, _D_prev_2620, _D_prev_2712, _G_T_2689, _G_stored_2692, _active_2621, _push_pull_condition_2695, D, G, ) = kernel_5924e495cb804d7d90a6549ab99256ba(_G_T_2689, __active_2621_stored_2690, __G_T_2689_stored_2691, G, _G_stored_2692, _D_prev_2620, _D_prev_2712, _active_2621, D, _push_pull_cost_2693, _push_pull_cost_2694, _push_pull_condition_2695)
                __active_2621_stored_2690 = glam_release!(__active_2621_stored_2690, glam_args)
                _push_pull_cost_2693 = glam_release!(_push_pull_cost_2693, glam_args)
                _push_pull_cost_2694 = glam_release!(_push_pull_cost_2694, glam_args)
                if _push_pull_condition_2695[]
                    _push_pull_condition_2695 = glam_release!(_push_pull_condition_2695, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(_G_T_2689, 0), ))
                    _short_circuit_5396 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__G_T_2689_stored_2691, _D_prev_2620, _D_prev_2712, _G_T_2689, _G_stored_2692, D, D_new, G, ) = kernel_0b9282d7523a4b84bb71c6dd93413d01(_active_2621, _G_T_2689, __G_T_2689_stored_2691, _D_prev_2620, _D_prev_2712, _G_stored_2692, D, G, D_new, _short_circuit_5396, finch_size(_active_2621, 0), finch_size(_G_T_2689, 0))
                    _active_2621 = glam_release!(_active_2621, glam_args)
                    _short_circuit_5396 = glam_release!(_short_circuit_5396, glam_args)
                else
                    _push_pull_condition_2695 = glam_release!(_push_pull_condition_2695, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(G, 1), ))
                    (__G_T_2689_stored_2691, _D_prev_2620, _D_prev_2712, _G_T_2689, _G_stored_2692, D, D_new, G, ) = kernel_b9888b2f3a5343b3a6444ee6a2cf20b7(_active_2621, G, __G_T_2689_stored_2691, _D_prev_2620, _D_prev_2712, _G_T_2689, _G_stored_2692, D, D_new, finch_size(_active_2621, 0), finch_size(G, 1))
                    _active_2621 = glam_release!(_active_2621, glam_args)
                end
                _changed_2711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2689_stored_2691, _D_prev_2620, _G_T_2689, _G_stored_2692, _changed_2711, D, G, ) = kernel_2395aeac0e594ac4957be095ce194e3c(D, D_new, _D_prev_2712, __G_T_2689_stored_2691, _D_prev_2620, _G_T_2689, _G_stored_2692, G, _changed_2711, finch_size(D, 0), finch_size(D_new, 0))
                _D_prev_2712 = glam_release!(_D_prev_2712, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_2711 = glam_release!(_changed_2711, glam_args)
            break
        end
        _changed_2714 = glam_release!(_changed_2714, glam_args)
    end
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
