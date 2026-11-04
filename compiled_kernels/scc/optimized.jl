module Glam_scc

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#1428 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1428, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_d3b6bb95fa694fd9955a76763b05f423(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), alive :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_T_staged#1463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: G, G_T, alive
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = 1
        v5 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_e7aa80c4717b43cc80856e6b3a8272a0(v0,v1,v2,v3,v4,v5,v9,v10)
        v3 .= false
        for v11 = 1:v4
            for v12 = 1:v5
                if !isequal(v0[v12,v11],false)
                    v3[v11,v12] <<Finch.initwrite(false)>>= v0[v12,v11]
                end
            end
        end
        v2 .= false
        for v13 = 1:v9
            for v14 = 1:v10
                if !isequal(v3[v14,v13],false)
                    v2[v14,v13] <<Finch.initwrite(false)>>= v3[v14,v13]
                end
            end
        end
        return v0,v2,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), alive :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), n :: FiberTensorFType(ElementLevelFType(fv=0)), ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), has_out :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), has_in :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), FW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), BW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), nvals :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#1446, BW, FW, ind, labels, n
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v18 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_6bfed7153faa4708ad759244229cc9b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v21,v22)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v1 .= false
        for v25 = 1:v14
            v1[v25] <<Finch.initwrite(false)>>= true
        end
        v4 .= 0
        for v26 = 1:v14
            v4[v26] <<Finch.initwrite(0)>>= ifelse(Finch.and(!isequal(v1[v26],false),!isequal(v1[v26],false)),(v26 - 1),0)
        end
        v5 .= false
        for v27 = 1:v12
            for v28 = 1:v13
                v5[v27] |= v0[v28,v27]
            end
        end
        v6 .= false
        for v29 = 1:v12
            for v30 = 1:v13
                v6[v30] |= v0[v30,v29]
            end
        end
        v7 .= 0
        for v31 = 1:v18
            v7[v31] <<Finch.initwrite(0)>>= ifelse(Finch.and(v5[v31],v6[v31]),v3[],v4[v31])
        end
        v8 .= false
        for v32 = 1:v12
            for v33 = 1:v13
                if !isequal(Finch.and(v0[v33,v32],isequal(v7[v32],v7[v33])),false)
                    v8[v33,v32] <<Finch.initwrite(false)>>= Finch.and(v0[v33,v32],isequal(v7[v32],v7[v33]))
                end
            end
        end
        v9 .= false
        for v34 = 1:v15
            for v35 = 1:v16
                if !isequal(Finch.and(v2[v35,v34],isequal(v7[v34],v7[v35])),false)
                    v9[v35,v34] <<Finch.initwrite(false)>>= Finch.and(v2[v35,v34],isequal(v7[v34],v7[v35]))
                end
            end
        end
        v10 .= 0
        for v36 = 1:v21
            for v37 = 1:v22
                v10[] += v8[v37,v36]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v11,v9,v8,v4,v7,v3
    end
end)

# block kernel 3
# arguments: ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), BW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), FW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), n :: FiberTensorFType(ElementLevelFType(fv=0)), f :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), #changed#1451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#1451, BW, FW, f, ind, labels, n
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
    Finch.@finch_kernel function kernel_608e27dda6334dd4a86aa66f8560bc58(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= 9223372036854775807
        for v14 = 1:v7
            v5[v14] <<Finch.initwrite(9223372036854775807)>>= v0[v14]
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v6,v1,v2,v5,v0,v3,v4
    end
end)

# block kernel 4
# arguments: f :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), FW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), BW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), n :: FiberTensorFType(ElementLevelFType(fv=0)), #f_prev#1452 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), t :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), #changed#1451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#1451, BW, FW, f, ind, labels, n
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c3eb244c811c4925a8d73f4b00c94604(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v17)
        v6 .= 9223372036854775807
        for v18 = 1:v9
            v6[v18] <<Finch.initwrite(9223372036854775807)>>= v0[v18]
        end
        v7 .= 9223372036854775807
        for v19 = 1:v10
            for v20 = 1:v11
                v7[v20] <<min>>= ifelse(Finch.and(!isequal(v1[v20,v19],false),!isequal(v0[v19],9223372036854775807)),v0[v19],9223372036854775807)
            end
        end
        for v21 = 1:v17
            v0[v21] <<min>>= v7[v21]
        end
        v8 .= false
        for v22 = 1:v9
            v8[] |= !isequal(v0[v22],v6[v22])
        end
        return v8,v2,v1,v0,v3,v4,v5
    end
end)

# block kernel 5
# arguments: f :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), BW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), FW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), n :: FiberTensorFType(ElementLevelFType(fv=0)), b :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), #changed#1454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#1454, BW, FW, b, f, ind, labels, n
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_00ed8debfef34356a5d4477a833275fb(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= 9223372036854775807
        for v16 = 1:v8
            v6[v16] <<Finch.initwrite(9223372036854775807)>>= ifelse(isequal(v0[v16],v1[v16]),v1[v16],9223372036854775807)
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v7,v2,v3,v6,v0,v1,v4,v5
    end
end)

# block kernel 6
# arguments: b :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), BW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), FW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), f :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), n :: FiberTensorFType(ElementLevelFType(fv=0)), #b_prev#1455 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), u :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), #changed#1454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#1454, BW, FW, b, f, ind, labels, n
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
        v12 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_bd03cf1e649a48a2b5e33648cefbe600(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v19)
        v7 .= 9223372036854775807
        for v20 = 1:v10
            v7[v20] <<Finch.initwrite(9223372036854775807)>>= v0[v20]
        end
        v8 .= 9223372036854775807
        for v21 = 1:v11
            for v22 = 1:v12
                v8[v22] <<min>>= ifelse(Finch.and(!isequal(v1[v22,v21],false),!isequal(v0[v21],9223372036854775807)),v0[v21],9223372036854775807)
            end
        end
        for v23 = 1:v19
            v0[v23] <<min>>= v8[v23]
        end
        v9 .= false
        for v24 = 1:v10
            v9[] |= !isequal(v0[v24],v7[v24])
        end
        return v9,v1,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 7
# arguments: f :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), b :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=9223372036854775807))), labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), FW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), BW :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), n :: FiberTensorFType(ElementLevelFType(fv=0)), found :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #FW#1426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #BW#1427 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), nvals :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#1446, BW, FW, ind, labels, n
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v20 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_ba01ff32588247e0a1c4f98119f913dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v17,v18,v20,v21,v22)
        v7 .= false
        for v25 = 1:v12
            v7[v25] <<Finch.initwrite(false)>>= isequal(v0[v25],v1[v25])
        end
        for v26 = 1:v20
            v2[v26] <<min>>= ifelse(v7[v26],v0[v26],9223372036854775807)
        end
        v8 .= false
        for v27 = 1:v15
            if isequal(v7[v27],false)
                for v28 = 1:v16
                    if !isequal(Finch.and(Finch.and(Finch.and(Finch.and(v3[v28,v27],!(v7[v27])),!(v7[v28])),isequal(v0[v27],v0[v28])),isequal(v1[v27],v1[v28])),false)
                        v8[v28,v27] <<Finch.initwrite(false)>>= Finch.and(Finch.and(Finch.and(Finch.and(v3[v28,v27],!(v7[v27])),!(v7[v28])),isequal(v0[v27],v0[v28])),isequal(v1[v27],v1[v28]))
                    end
                end
            end
        end
        v9 .= false
        for v29 = 1:v17
            if isequal(v7[v29],false)
                for v30 = 1:v18
                    if !isequal(Finch.and(Finch.and(Finch.and(Finch.and(v4[v30,v29],!(v7[v29])),!(v7[v30])),isequal(v0[v29],v0[v30])),isequal(v1[v29],v1[v30])),false)
                        v9[v30,v29] <<Finch.initwrite(false)>>= Finch.and(Finch.and(Finch.and(Finch.and(v4[v30,v29],!(v7[v29])),!(v7[v30])),isequal(v0[v29],v0[v30])),isequal(v1[v29],v1[v30]))
                    end
                end
            end
        end
        v10 .= 0
        for v31 = 1:v21
            for v32 = 1:v22
                v10[] += v8[v32,v31]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v11,v9,v8,v5,v2,v6
    end
end)

# block kernel 8
# arguments: labels :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), n :: FiberTensorFType(ElementLevelFType(fv=0)), ind :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #labels#1425 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: labels
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = 1
    Finch.@finch_kernel function kernel_9486dc8cc3dc46fa9514e4e679902649(v0,v1,v2,v3,v4)
        v3 .= 0
        for v7 = 1:v4
            v3[v7] <<Finch.initwrite(0)>>= ifelse(isequal(v0[v7],v1[]),v2[v7],v0[v7])
        end
        return v3
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1, 1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(9223372036854775807, fill(Int64(9223372036854775807), d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function scc(G)
    local _init_arg_1428, alive, _G_T_found_1448, G_T, _G_T_staged_1463, n, ind, has_out, has_in, labels, FW, BW, nvals, _condition_1446, f, _changed_1451, _f_prev_1452, t, b, _changed_1454, _b_prev_1455, u, found, _FW_1426, _BW_1427, _labels_1425
    glam_args = (G, )
    _init_arg_1428 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1428, G, ) = kernel_d3b6bb95fa694fd9955a76763b05f423(G, _init_arg_1428)
    alive = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1428[]))), Int(_init_arg_1428[])))
    _init_arg_1428 = glam_release!(_init_arg_1428, glam_args)
    _G_T_found_1448 = glam_has_transpose(G, (1, 0,))
    if _G_T_found_1448[]
        _G_T_found_1448 = glam_release!(_G_T_found_1448, glam_args)
        G_T = glam_transpose(G, (1, 0,))
    else
        _G_T_found_1448 = glam_release!(_G_T_found_1448, glam_args)
        G_T = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), finch_size(G, 0), ))
        _G_T_staged_1463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), finch_size(G, 0), ))
        (G, G_T, alive, ) = kernel_e7aa80c4717b43cc80856e6b3a8272a0(G, alive, G_T, _G_T_staged_1463, finch_size(G, 0), finch_size(G, 1), finch_size(_G_T_staged_1463, 0), finch_size(_G_T_staged_1463, 1))
        _G_T_staged_1463 = glam_release!(_G_T_staged_1463, glam_args)
    end
    n = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    ind = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 0), ))
    has_out = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), ))
    has_in = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), ))
    labels = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 0), ))
    FW = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), finch_size(G, 0), ))
    BW = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), finch_size(G, 0), ))
    nvals = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_1446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
    (_condition_1446, BW, FW, ind, labels, n, ) = kernel_6bfed7153faa4708ad759244229cc9b5(G, alive, G_T, n, ind, has_out, has_in, labels, FW, BW, nvals, _condition_1446, finch_size(G, 0), finch_size(G, 1), finch_size(alive, 0), finch_size(G_T, 0), finch_size(G_T, 1), finch_size(has_out, 0), finch_size(FW, 0), finch_size(FW, 1))
    G_T = glam_release!(G_T, glam_args)
    alive = glam_release!(alive, glam_args)
    has_in = glam_release!(has_in, glam_args)
    has_out = glam_release!(has_out, glam_args)
    nvals = glam_release!(nvals, glam_args)
    while _condition_1446[]
        _condition_1446 = glam_release!(_condition_1446, glam_args)
        f = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(ind, 0), ))
        _changed_1451 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_changed_1451, BW, FW, f, ind, labels, n, ) = kernel_608e27dda6334dd4a86aa66f8560bc58(ind, BW, FW, labels, n, f, _changed_1451, finch_size(ind, 0))
        while _changed_1451[]
            _changed_1451 = glam_release!(_changed_1451, glam_args)
            _f_prev_1452 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(f, 0), ))
            t = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(f, 0), ))
            _changed_1451 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_changed_1451, BW, FW, f, ind, labels, n, ) = kernel_c3eb244c811c4925a8d73f4b00c94604(f, FW, BW, ind, labels, n, _f_prev_1452, t, _changed_1451, finch_size(f, 0), finch_size(FW, 0), finch_size(FW, 1), finch_size(t, 0))
            _f_prev_1452 = glam_release!(_f_prev_1452, glam_args)
            t = glam_release!(t, glam_args)
        end
        _changed_1451 = glam_release!(_changed_1451, glam_args)
        b = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(f, 0), ))
        _changed_1454 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_changed_1454, BW, FW, b, f, ind, labels, n, ) = kernel_00ed8debfef34356a5d4477a833275fb(f, ind, BW, FW, labels, n, b, _changed_1454, finch_size(f, 0))
        while _changed_1454[]
            _changed_1454 = glam_release!(_changed_1454, glam_args)
            _b_prev_1455 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(b, 0), ))
            u = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(b, 0), ))
            _changed_1454 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_changed_1454, BW, FW, b, f, ind, labels, n, ) = kernel_bd03cf1e649a48a2b5e33648cefbe600(b, BW, FW, f, ind, labels, n, _b_prev_1455, u, _changed_1454, finch_size(b, 0), finch_size(BW, 0), finch_size(BW, 1), finch_size(u, 0))
            _b_prev_1455 = glam_release!(_b_prev_1455, glam_args)
            u = glam_release!(u, glam_args)
        end
        _changed_1454 = glam_release!(_changed_1454, glam_args)
        found = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(f, 0), ))
        _FW_1426 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(f, 0), finch_size(f, 0), ))
        _BW_1427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(f, 0), finch_size(f, 0), ))
        nvals = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_1446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        glam_release!(BW, glam_args)
        glam_release!(FW, glam_args)
        (_condition_1446, BW, FW, ind, labels, n, ) = kernel_ba01ff32588247e0a1c4f98119f913dd(f, b, labels, FW, BW, ind, n, found, _FW_1426, _BW_1427, nvals, _condition_1446, finch_size(f, 0), finch_size(FW, 0), finch_size(FW, 1), finch_size(BW, 0), finch_size(BW, 1), finch_size(found, 0), finch_size(_FW_1426, 0), finch_size(_FW_1426, 1))
        b = glam_release!(b, glam_args)
        f = glam_release!(f, glam_args)
        found = glam_release!(found, glam_args)
        nvals = glam_release!(nvals, glam_args)
    end
    _condition_1446 = glam_release!(_condition_1446, glam_args)
    _labels_1425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(labels, 0), ))
    glam_release!(labels, glam_args)
    (labels, ) = kernel_9486dc8cc3dc46fa9514e4e679902649(labels, n, ind, _labels_1425, finch_size(labels, 0))
    BW = glam_release!(BW, glam_args)
    FW = glam_release!(FW, glam_args)
    ind = glam_release!(ind, glam_args)
    n = glam_release!(n, glam_args)
    return (labels, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = scc(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
