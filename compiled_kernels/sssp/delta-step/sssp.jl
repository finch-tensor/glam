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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13831 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13831, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0fa16b7689dd457183e76d1bf2b37e35(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13867 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13868 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13868, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_2b56f4fdd9b54cfeb4e6130cc0420b41(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#13845 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13866, #delta#13833, #start#13834, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_4425074e0e8e4739bee4efe9f8f6e37e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2[] := 2.0
        v3 .= Inf
        for v9 = 1:v6
            v3[] <<min>>= v0[v9]
        end
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= Finch.or(isequal(v1[v11,v10],Inf),!((v2[] <= v1[v11,v10])))
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13846 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13847 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13846, #condition#13854, #delta#13833, #start#13834, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_49b87615bc0e4b429007cfee59b33d5a(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13846 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13835 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13848 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13853 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13835, #bucket#13846, #condition#13853, #delta#13833, #hi#13850, #lo#13849, #start#13834, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f4e912d2d4fc4a579701b82490d35560(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v14 = 1:v10
            v7[v14] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v14] >= v5[]),(v3[v14] < v6[])),v3[v14],Inf)
        end
        v8 .= 0
        for v15 = 1:v13
            v8[] += !isequal(v7[v15],Inf)
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v7,v1,v9,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: #D_bucket#13835 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13846 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#13836 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13851 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#13848 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13853 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13835, #bucket#13846, #condition#13853, #delta#13833, #hi#13850, #lo#13849, #start#13834, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c70949227f5542919d71a468ad619ff8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v17)
        v9 .= Inf
        for v18 = 1:v16
            if !isequal(v8[v18],Inf)
                for v19 = 1:v14
                    if !isequal((v8[v18] + v1[v19,v18]),Inf)
                        v9[v19] <<min>>= (v8[v18] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v17
            v2[v20] <<min>>= v9[v20]
        end
        v0 .= Inf
        for v21 = 1:v15
            v0[v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v21] >= v3[]),(v2[v21] < v4[])),v2[v21],Inf)
        end
        v10 .= 0
        for v22 = 1:v12
            v10[] += !isequal(v0[v22],v8[v22])
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v11,v6,v4,v3,v7,v2,v1
    end
end)

# block kernel 6
# arguments: #bucket#13846 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13847 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13846, #condition#13854, #delta#13833, #start#13834, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
    Finch.@finch_kernel function kernel_a5c87242019548fa8c91f0eb27a20e35(v0,v1,v2,v3,v4,v5,v6,v7)
        v0[] += 1
        v5 .= 0
        for v10 = 1:v7
            v5[] += Finch.and((v1[v10] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v10],Inf))
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

# block kernel 7
# arguments: #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13839 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13855 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13856 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13842, #G_L#13839, #bucket#13855, #condition#13865, #delta#13833, #start#13834, D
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
    Finch.@finch_kernel function kernel_56432a4855984c348c820baed2615bf0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 8
# arguments: #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13855 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13839 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13835 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#13857 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13835, #G_H#13842, #G_L#13839, #bucket#13855, #condition#13864, #delta#13833, #hi#13859, #lo#13858, #start#13834, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_51ad4c31f4bd400d8bdeb29db61d07ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6[] := (v0[] + (v1[] * v2[]))
        v7[] := (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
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

# block kernel 9
# arguments: #D_bucket#13835 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13839 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13855 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#13836 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13860 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#13857 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13835, #G_H#13842, #G_L#13839, #bucket#13855, #condition#13864, #delta#13833, #hi#13859, #lo#13858, #start#13834, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v16 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_941dd06be0924dd192043cccc8cdb4d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v19,v20)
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
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v16
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v13
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v0,v5,v1,v6,v12,v7,v4,v3,v8,v2
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13842 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13855 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13834 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13839 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13835 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13862 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13856 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#13842, #G_L#13839, #bucket#13855, #condition#13865, #delta#13833, #start#13834, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_43f969288d524d099e1edf9b92bb673f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v12
            v8[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf)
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
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13869 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13869, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f7fb32b9d9fb45c8bddf1ffe0b6a9936(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13870 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13869 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13869, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_ab62202c007744e69d1b09c26c262431(v0,v1,v2,v3,v4,v5,v7,v9)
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
        for v14 = 1:v5
            v4[] |= !isequal(v0[v14],v2[v14])
        end
        return v4,v0,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_13831, D, _ok_13867, _condition_13868, _delta_13833, _start_13834, _ok_13845, _condition_13866, _bucket_13846, _remaining_13847, _condition_13854, _lo_13849, _hi_13850, _D_bucket_13835, _count_13848, _condition_13853, _D_bucket_prev_13836, _D_reached_13851, _G_L_13839, _G_H_13842, _bucket_13855, _remaining_13856, _condition_13865, _lo_13858, _hi_13859, _count_13857, _condition_13864, _D_reached_13860, _D_reached_heavy_13862, _changed_13869, _D_prev_13870, D_new
    glam_args = (G, source, )
    _init_arg_13831 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13831, G, source, ) = kernel_0fa16b7689dd457183e76d1bf2b37e35(G, source, _init_arg_13831)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13831[]))), Int(_init_arg_13831[])))
    _init_arg_13831 = glam_release!(_init_arg_13831, glam_args)
    _ok_13867 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_13868 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_13868, D, G, ) = kernel_2b56f4fdd9b54cfeb4e6130cc0420b41(D, source, G, _ok_13867, _condition_13868, finch_size(G, 0), finch_size(G, 1))
    _ok_13867 = glam_release!(_ok_13867, glam_args)
    if _condition_13868[]
        _condition_13868 = glam_release!(_condition_13868, glam_args)
        _delta_13833 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_13834 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_13845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_13866 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_13866, _delta_13833, _start_13834, D, G, ) = kernel_4425074e0e8e4739bee4efe9f8f6e37e(D, G, _delta_13833, _start_13834, _ok_13845, _condition_13866, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_13845 = glam_release!(_ok_13845, glam_args)
        if _condition_13866[]
            _condition_13866 = glam_release!(_condition_13866, glam_args)
            _bucket_13846 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_13847 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_13854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_13846, _condition_13854, _delta_13833, _start_13834, D, G, ) = kernel_49b87615bc0e4b429007cfee59b33d5a(_delta_13833, _start_13834, D, G, _bucket_13846, _remaining_13847, _condition_13854)
            _remaining_13847 = glam_release!(_remaining_13847, glam_args)
            while _condition_13854[]
                _condition_13854 = glam_release!(_condition_13854, glam_args)
                _lo_13849 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_13850 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_13835 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_13848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13853 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_13835, _bucket_13846, _condition_13853, _delta_13833, _hi_13850, _lo_13849, _start_13834, D, G, ) = kernel_f4e912d2d4fc4a579701b82490d35560(_start_13834, _bucket_13846, _delta_13833, D, G, _lo_13849, _hi_13850, _D_bucket_13835, _count_13848, _condition_13853, finch_size(D, 0), finch_size(_D_bucket_13835, 0))
                _count_13848 = glam_release!(_count_13848, glam_args)
                while _condition_13853[]
                    _condition_13853 = glam_release!(_condition_13853, glam_args)
                    _D_bucket_prev_13836 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13835, 0), ))
                    _D_reached_13851 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_13835, 0), ))
                    _count_13848 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_13853 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_13836, _D_bucket_13835 = _D_bucket_13835, _D_bucket_prev_13836
                    (_D_bucket_13835, _bucket_13846, _condition_13853, _delta_13833, _hi_13850, _lo_13849, _start_13834, D, G, ) = kernel_c70949227f5542919d71a468ad619ff8(_D_bucket_13835, G, D, _lo_13849, _hi_13850, _bucket_13846, _delta_13833, _start_13834, _D_bucket_prev_13836, _D_reached_13851, _count_13848, _condition_13853, finch_size(_D_bucket_13835, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_13836, 0), finch_size(_D_reached_13851, 0))
                    _D_bucket_prev_13836 = glam_release!(_D_bucket_prev_13836, glam_args)
                    _D_reached_13851 = glam_release!(_D_reached_13851, glam_args)
                    _count_13848 = glam_release!(_count_13848, glam_args)
                end
                _condition_13853 = glam_release!(_condition_13853, glam_args)
                _remaining_13847 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_13846, _condition_13854, _delta_13833, _start_13834, D, G, ) = kernel_a5c87242019548fa8c91f0eb27a20e35(_bucket_13846, D, _start_13834, _delta_13833, G, _remaining_13847, _condition_13854, finch_size(D, 0))
                _D_bucket_13835 = glam_release!(_D_bucket_13835, glam_args)
                _hi_13850 = glam_release!(_hi_13850, glam_args)
                _lo_13849 = glam_release!(_lo_13849, glam_args)
                _remaining_13847 = glam_release!(_remaining_13847, glam_args)
            end
            _condition_13854 = glam_release!(_condition_13854, glam_args)
            _bucket_13846 = glam_release!(_bucket_13846, glam_args)
            _delta_13833 = glam_release!(_delta_13833, glam_args)
            _start_13834 = glam_release!(_start_13834, glam_args)
        else
            _condition_13866 = glam_release!(_condition_13866, glam_args)
            _G_L_13839 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13842 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13855 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_13856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_13865 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_13842, _G_L_13839, _bucket_13855, _condition_13865, _delta_13833, _start_13834, D, ) = kernel_56432a4855984c348c820baed2615bf0(_delta_13833, G, _start_13834, D, _G_L_13839, _G_H_13842, _bucket_13855, _remaining_13856, _condition_13865, finch_size(G, 0), finch_size(G, 1))
            _remaining_13856 = glam_release!(_remaining_13856, glam_args)
            while _condition_13865[]
                _condition_13865 = glam_release!(_condition_13865, glam_args)
                _lo_13858 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_13859 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_13835 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_13857 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_13835, _G_H_13842, _G_L_13839, _bucket_13855, _condition_13864, _delta_13833, _hi_13859, _lo_13858, _start_13834, D, ) = kernel_51ad4c31f4bd400d8bdeb29db61d07ef(_start_13834, _bucket_13855, _delta_13833, D, _G_H_13842, _G_L_13839, _lo_13858, _hi_13859, _D_bucket_13835, _count_13857, _condition_13864, finch_size(D, 0), finch_size(_D_bucket_13835, 0))
                _count_13857 = glam_release!(_count_13857, glam_args)
                while _condition_13864[]
                    _condition_13864 = glam_release!(_condition_13864, glam_args)
                    _D_bucket_prev_13836 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13835, 0), ))
                    _D_reached_13860 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_13835, 0), ))
                    _count_13857 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_13864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_13836, _D_bucket_13835 = _D_bucket_13835, _D_bucket_prev_13836
                    (_D_bucket_13835, _G_H_13842, _G_L_13839, _bucket_13855, _condition_13864, _delta_13833, _hi_13859, _lo_13858, _start_13834, D, ) = kernel_941dd06be0924dd192043cccc8cdb4d3(_D_bucket_13835, _G_L_13839, D, _lo_13858, _hi_13859, _G_H_13842, _bucket_13855, _delta_13833, _start_13834, _D_bucket_prev_13836, _D_reached_13860, _count_13857, _condition_13864, finch_size(_D_bucket_13835, 0), finch_size(_G_L_13839, 1), finch_size(D, 0), finch_size(_D_bucket_prev_13836, 0), finch_size(_D_reached_13860, 0))
                    _D_bucket_prev_13836 = glam_release!(_D_bucket_prev_13836, glam_args)
                    _D_reached_13860 = glam_release!(_D_reached_13860, glam_args)
                    _count_13857 = glam_release!(_count_13857, glam_args)
                end
                _condition_13864 = glam_release!(_condition_13864, glam_args)
                _D_bucket_13835 = glam_release!(_D_bucket_13835, glam_args)
                _D_bucket_13835 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_13862 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_13856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13865 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_13842, _G_L_13839, _bucket_13855, _condition_13865, _delta_13833, _start_13834, D, ) = kernel_43f969288d524d099e1edf9b92bb673f(D, _lo_13858, _hi_13859, _G_H_13842, _bucket_13855, _start_13834, _delta_13833, _G_L_13839, _D_bucket_13835, _D_reached_heavy_13862, _remaining_13856, _condition_13865, finch_size(D, 0), finch_size(_G_H_13842, 1), finch_size(_D_bucket_13835, 0), finch_size(_D_reached_heavy_13862, 0))
                _D_bucket_13835 = glam_release!(_D_bucket_13835, glam_args)
                _D_reached_heavy_13862 = glam_release!(_D_reached_heavy_13862, glam_args)
                _hi_13859 = glam_release!(_hi_13859, glam_args)
                _lo_13858 = glam_release!(_lo_13858, glam_args)
                _remaining_13856 = glam_release!(_remaining_13856, glam_args)
            end
            _condition_13865 = glam_release!(_condition_13865, glam_args)
            _G_H_13842 = glam_release!(_G_H_13842, glam_args)
            _G_L_13839 = glam_release!(_G_L_13839, glam_args)
            _bucket_13855 = glam_release!(_bucket_13855, glam_args)
            _delta_13833 = glam_release!(_delta_13833, glam_args)
            _start_13834 = glam_release!(_start_13834, glam_args)
        end
    else
        _condition_13868 = glam_release!(_condition_13868, glam_args)
        _changed_13869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_13869, D, G, ) = kernel_f7fb32b9d9fb45c8bddf1ffe0b6a9936(D, G, _changed_13869)
        while _changed_13869[]
            _changed_13869 = glam_release!(_changed_13869, glam_args)
            _D_prev_13870 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_13869 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_13869, D, G, ) = kernel_ab62202c007744e69d1b09c26c262431(D, G, _D_prev_13870, D_new, _changed_13869, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _D_prev_13870 = glam_release!(_D_prev_13870, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_13869 = glam_release!(_changed_13869, glam_args)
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
