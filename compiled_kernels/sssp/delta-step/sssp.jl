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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#11379 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#11379, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_2e079ff961e04fa4a79a3d6f4f78d97b(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#11415 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#11416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#11416, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_062be1682f924bb286c483075a21b87f(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#11393 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#11414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#11414, #delta#11381, #start#11382, D, G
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
    Finch.@finch_kernel function kernel_a2dea4d5cd3f44cb93024501df922ac4(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11394 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#11395 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#11394, #condition#11402, #delta#11381, #start#11382, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d7ed74d30ee04f6b9611806ca77966fe(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#11394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#11397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11383 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11383, #bucket#11394, #condition#11401, #delta#11381, #hi#11398, #lo#11397, #start#11382, D, G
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
    Finch.@finch_kernel function kernel_7ee3a43ad93e45649fd0aca0b2cf2b0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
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
# arguments: #D_bucket#11383 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#11394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#11384 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11399 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11383, #bucket#11394, #condition#11401, #delta#11381, #hi#11398, #lo#11397, #start#11382, D, G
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
    Finch.@finch_kernel function kernel_3643109dd0934c54bd13cb81be589569(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v15,v16,v17)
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
# arguments: #bucket#11394 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#11395 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#11394, #condition#11402, #delta#11381, #start#11382, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
    Finch.@finch_kernel function kernel_500ffb98b5d349b4b2b44e4535ff78f9(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#11390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11403 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#11404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#11390, #G_L#11387, #bucket#11403, #condition#11413, #delta#11381, #start#11382, D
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
    Finch.@finch_kernel function kernel_cb877d5dca3c4c0f983d91892764bd75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#11403 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#11390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#11387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#11406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#11383 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#11405 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11383, #G_H#11390, #G_L#11387, #bucket#11403, #condition#11412, #delta#11381, #hi#11407, #lo#11406, #start#11382, D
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
    Finch.@finch_kernel function kernel_f8923364642844478bacd1bdbc37b5ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
# arguments: #D_bucket#11383 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#11387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#11390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11403 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#11384 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#11408 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#11405 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#11383, #G_H#11390, #G_L#11387, #bucket#11403, #condition#11412, #delta#11381, #hi#11407, #lo#11406, #start#11382, D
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
    Finch.@finch_kernel function kernel_73c439812f334dd6b99d413418629e27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v19,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#11406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#11407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#11390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#11403 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#11382 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#11381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#11387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#11383 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#11410 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#11404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#11413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#11390, #G_L#11387, #bucket#11403, #condition#11413, #delta#11381, #start#11382, D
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
    Finch.@finch_kernel function kernel_0a6e18e422104107a5abcfbe7b7dcdb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#11417 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#11417, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4f173e29fc09499fafd2357a42e66463(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#11418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#11417 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#11417, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_25e49b4d331d46c79ea0073245db9cd6(v0,v1,v2,v3,v4,v5,v7,v9)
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
    local _init_arg_11379, D, _ok_11415, _condition_11416, _delta_11381, _start_11382, _ok_11393, _condition_11414, _bucket_11394, _remaining_11395, _condition_11402, _lo_11397, _hi_11398, _D_bucket_11383, _count_11396, _condition_11401, _D_bucket_prev_11384, _D_reached_11399, _G_L_11387, _G_H_11390, _bucket_11403, _remaining_11404, _condition_11413, _lo_11406, _hi_11407, _count_11405, _condition_11412, _D_reached_11408, _D_reached_heavy_11410, _changed_11417, _D_prev_11418, D_new
    glam_args = (G, source, )
    _init_arg_11379 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_11379, G, source, ) = kernel_2e079ff961e04fa4a79a3d6f4f78d97b(G, source, _init_arg_11379)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11379[]))), Int(_init_arg_11379[])))
    _init_arg_11379 = glam_release!(_init_arg_11379, glam_args)
    _ok_11415 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_11416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_11416, D, G, ) = kernel_062be1682f924bb286c483075a21b87f(D, source, G, _ok_11415, _condition_11416, finch_size(G, 0), finch_size(G, 1))
    _ok_11415 = glam_release!(_ok_11415, glam_args)
    if _condition_11416[]
        _condition_11416 = glam_release!(_condition_11416, glam_args)
        _delta_11381 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_11382 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_11393 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_11414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_11414, _delta_11381, _start_11382, D, G, ) = kernel_a2dea4d5cd3f44cb93024501df922ac4(D, G, _delta_11381, _start_11382, _ok_11393, _condition_11414, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_11393 = glam_release!(_ok_11393, glam_args)
        if _condition_11414[]
            _condition_11414 = glam_release!(_condition_11414, glam_args)
            _bucket_11394 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_11395 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_11402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_11394, _condition_11402, _delta_11381, _start_11382, D, G, ) = kernel_d7ed74d30ee04f6b9611806ca77966fe(_delta_11381, _start_11382, D, G, _bucket_11394, _remaining_11395, _condition_11402)
            _remaining_11395 = glam_release!(_remaining_11395, glam_args)
            while _condition_11402[]
                _condition_11402 = glam_release!(_condition_11402, glam_args)
                _lo_11397 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_11398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_11383 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_11396 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_11383, _bucket_11394, _condition_11401, _delta_11381, _hi_11398, _lo_11397, _start_11382, D, G, ) = kernel_7ee3a43ad93e45649fd0aca0b2cf2b0b(_start_11382, _bucket_11394, _delta_11381, D, G, _lo_11397, _hi_11398, _D_bucket_11383, _count_11396, _condition_11401, finch_size(D, 0), finch_size(_D_bucket_11383, 0))
                _count_11396 = glam_release!(_count_11396, glam_args)
                while _condition_11401[]
                    _condition_11401 = glam_release!(_condition_11401, glam_args)
                    _D_bucket_prev_11384 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_11383, 0), ))
                    _D_reached_11399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_11383, 0), ))
                    _count_11396 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_11401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_11384, _D_bucket_11383 = _D_bucket_11383, _D_bucket_prev_11384
                    (_D_bucket_11383, _bucket_11394, _condition_11401, _delta_11381, _hi_11398, _lo_11397, _start_11382, D, G, ) = kernel_3643109dd0934c54bd13cb81be589569(_D_bucket_11383, G, D, _lo_11397, _hi_11398, _bucket_11394, _delta_11381, _start_11382, _D_bucket_prev_11384, _D_reached_11399, _count_11396, _condition_11401, finch_size(_D_bucket_11383, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_11384, 0), finch_size(_D_reached_11399, 0))
                    _D_bucket_prev_11384 = glam_release!(_D_bucket_prev_11384, glam_args)
                    _D_reached_11399 = glam_release!(_D_reached_11399, glam_args)
                    _count_11396 = glam_release!(_count_11396, glam_args)
                end
                _condition_11401 = glam_release!(_condition_11401, glam_args)
                _remaining_11395 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_11394, _condition_11402, _delta_11381, _start_11382, D, G, ) = kernel_500ffb98b5d349b4b2b44e4535ff78f9(_bucket_11394, D, _start_11382, _delta_11381, G, _remaining_11395, _condition_11402, finch_size(D, 0))
                _D_bucket_11383 = glam_release!(_D_bucket_11383, glam_args)
                _hi_11398 = glam_release!(_hi_11398, glam_args)
                _lo_11397 = glam_release!(_lo_11397, glam_args)
                _remaining_11395 = glam_release!(_remaining_11395, glam_args)
            end
            _condition_11402 = glam_release!(_condition_11402, glam_args)
            _bucket_11394 = glam_release!(_bucket_11394, glam_args)
            _delta_11381 = glam_release!(_delta_11381, glam_args)
            _start_11382 = glam_release!(_start_11382, glam_args)
        else
            _condition_11414 = glam_release!(_condition_11414, glam_args)
            _G_L_11387 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_11390 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_11403 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_11404 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_11413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_11390, _G_L_11387, _bucket_11403, _condition_11413, _delta_11381, _start_11382, D, ) = kernel_cb877d5dca3c4c0f983d91892764bd75(_delta_11381, G, _start_11382, D, _G_L_11387, _G_H_11390, _bucket_11403, _remaining_11404, _condition_11413, finch_size(G, 0), finch_size(G, 1))
            _remaining_11404 = glam_release!(_remaining_11404, glam_args)
            while _condition_11413[]
                _condition_11413 = glam_release!(_condition_11413, glam_args)
                _lo_11406 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_11407 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_11383 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_11405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_11383, _G_H_11390, _G_L_11387, _bucket_11403, _condition_11412, _delta_11381, _hi_11407, _lo_11406, _start_11382, D, ) = kernel_f8923364642844478bacd1bdbc37b5ec(_start_11382, _bucket_11403, _delta_11381, D, _G_H_11390, _G_L_11387, _lo_11406, _hi_11407, _D_bucket_11383, _count_11405, _condition_11412, finch_size(D, 0), finch_size(_D_bucket_11383, 0))
                _count_11405 = glam_release!(_count_11405, glam_args)
                while _condition_11412[]
                    _condition_11412 = glam_release!(_condition_11412, glam_args)
                    _D_bucket_prev_11384 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_11383, 0), ))
                    _D_reached_11408 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_11383, 0), ))
                    _count_11405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_11412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_11384, _D_bucket_11383 = _D_bucket_11383, _D_bucket_prev_11384
                    (_D_bucket_11383, _G_H_11390, _G_L_11387, _bucket_11403, _condition_11412, _delta_11381, _hi_11407, _lo_11406, _start_11382, D, ) = kernel_73c439812f334dd6b99d413418629e27(_D_bucket_11383, _G_L_11387, D, _lo_11406, _hi_11407, _G_H_11390, _bucket_11403, _delta_11381, _start_11382, _D_bucket_prev_11384, _D_reached_11408, _count_11405, _condition_11412, finch_size(_D_bucket_11383, 0), finch_size(_G_L_11387, 1), finch_size(D, 0), finch_size(_D_bucket_prev_11384, 0), finch_size(_D_reached_11408, 0))
                    _D_bucket_prev_11384 = glam_release!(_D_bucket_prev_11384, glam_args)
                    _D_reached_11408 = glam_release!(_D_reached_11408, glam_args)
                    _count_11405 = glam_release!(_count_11405, glam_args)
                end
                _condition_11412 = glam_release!(_condition_11412, glam_args)
                _D_bucket_11383 = glam_release!(_D_bucket_11383, glam_args)
                _D_bucket_11383 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_11410 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_11404 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_11413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_11390, _G_L_11387, _bucket_11403, _condition_11413, _delta_11381, _start_11382, D, ) = kernel_0a6e18e422104107a5abcfbe7b7dcdb7(D, _lo_11406, _hi_11407, _G_H_11390, _bucket_11403, _start_11382, _delta_11381, _G_L_11387, _D_bucket_11383, _D_reached_heavy_11410, _remaining_11404, _condition_11413, finch_size(D, 0), finch_size(_G_H_11390, 1), finch_size(_D_bucket_11383, 0), finch_size(_D_reached_heavy_11410, 0))
                _D_bucket_11383 = glam_release!(_D_bucket_11383, glam_args)
                _D_reached_heavy_11410 = glam_release!(_D_reached_heavy_11410, glam_args)
                _hi_11407 = glam_release!(_hi_11407, glam_args)
                _lo_11406 = glam_release!(_lo_11406, glam_args)
                _remaining_11404 = glam_release!(_remaining_11404, glam_args)
            end
            _condition_11413 = glam_release!(_condition_11413, glam_args)
            _G_H_11390 = glam_release!(_G_H_11390, glam_args)
            _G_L_11387 = glam_release!(_G_L_11387, glam_args)
            _bucket_11403 = glam_release!(_bucket_11403, glam_args)
            _delta_11381 = glam_release!(_delta_11381, glam_args)
            _start_11382 = glam_release!(_start_11382, glam_args)
        end
    else
        _condition_11416 = glam_release!(_condition_11416, glam_args)
        _changed_11417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_11417, D, G, ) = kernel_4f173e29fc09499fafd2357a42e66463(D, G, _changed_11417)
        while _changed_11417[]
            _changed_11417 = glam_release!(_changed_11417, glam_args)
            _D_prev_11418 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_11417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_11417, D, G, ) = kernel_25e49b4d331d46c79ea0073245db9cd6(D, G, _D_prev_11418, D_new, _changed_11417, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _D_prev_11418 = glam_release!(_D_prev_11418, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_11417 = glam_release!(_changed_11417, glam_args)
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
