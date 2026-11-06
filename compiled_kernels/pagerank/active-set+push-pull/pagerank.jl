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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#35270 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#35270, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_55306c4577fd48a6bd06f7a4f0acd8c0(v0,v1,v2,v3,v4)
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#35267 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#35276, #degree#35266, #rank#35267, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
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
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3f5127be91844ac69c266866dc526005(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v5 .= 0.0
        for v18 = 1:v12
            for v19 = 1:v13
                v5[v18] += v0[v19,v18]
            end
        end
        for v20 = 1:v15
            v6[v20] <<Finch.initwrite(0.0)>>= (max(v5[v20],1) / v1[])
        end
        v5 .= 0.0
        for v21 = 1:v16
            v5[v21] <<Finch.initwrite(0.0)>>= v6[v21]
        end
        v7[] <<Finch.initwrite(0.0)>>= ((1.0 - v1[]) / finch_size(v0,0))
        for v22 = 1:v14
            v2[v22] <<Finch.initwrite(0.0)>>= 1.0
        end
        for v23 = 1:v14
            v8[v23] <<Finch.initwrite(0.0)>>= (v2[v23] / finch_size(v0,0))
        end
        v2 .= 0.0
        for v24 = 1:v17
            v2[v24] <<Finch.initwrite(0.0)>>= v8[v24]
        end
        v9[] <<Finch.initwrite(0.0)>>= 1.0
        v10[] <<Finch.initwrite(0)>>= 0
        v11[] <<Finch.initwrite(false)>>= Finch.and((v10[] < v3[]),(v9[] > v4[]))
        return v11,v6,v8,v0,v5,v10,v3,v2,v7,v4
    end
end)

# block kernel 2
# arguments: #rank#35267 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#35285 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#35266, #init_arg#35285, #rank#35267, #weight_prev#35277, G, degree, iter, max_iter, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_0553f7531d744895a454a2666b5e801c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(0.0)>>= (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v1,v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#35267 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#35284 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#35278, #condition#35276, #degree#35266, #init_arg#35284, #new_rank#35268, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_17ab8b209f884ce6b0d46a07d415a465(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
        v11 .= 0.0
        for v28 = 1:v17
            if !isequal(v1[v28],0.0)
                for v29 = 1:v18
                    v11[v29] += (v0[v29,v28] * v1[v28])
                end
            end
        end
        for v30 = 1:v25
            v12[v30] <<Finch.initwrite(0.0)>>= (v11[v30] + v2[])
        end
        v13 .= 0.0
        for v31 = 1:v20
            v13[] += abs((v3[v31] - v12[v31]))
        end
        v14 .= 0.0
        for v32 = 1:v26
            v14[v32] <<Finch.initwrite(0.0)>>= v12[v32]
        end
        v4[] += 1
        v15[] <<Finch.initwrite(false)>>= Finch.and((v4[] < v5[]),(v13[] > v6[]))
        v16[] <<Finch.initwrite(0)>>= finch_size(v12,0)
        return v7,v15,v8,v16,v12,v11,v9,v0,v10,v4,v5,v14,v2,v6
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#35287 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_nonfill#35282, #active#35278, #condition#35276, #degree#35266, #init_arg#35287, #new_rank#35268, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_76884abe1e33433cb7f5d9ed8272a3fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= false
        for v28 = 1:v16
            for v29 = 1:v17
                if !isequal(!isequal(v0[v29,v28],0),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],0)
                end
            end
        end
        v15[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v14,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#35295 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_nonfill#35282, #condition#35276, #degree#35266, #init_arg#35295, #new_rank#35268, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a26e50f331b0409e872a1623f8d5dead(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] <<Finch.initwrite(false)>>= true
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v15,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 6
# arguments: ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_nonfill#35282, #condition#35276, #degree#35266, #new_rank#35268, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3679203cfcc44495a35f7f49ad891979(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#35266 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#35281 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_nonfill#35282, #active#35278, #active_result#35283, #condition#35276, #new_rank#35268, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v25 = 1
        v27 = 1
        v28 = 1
        v31 = 1
        v36 = 1
        v37 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_5823c92a00ca454295d1bdf791570f1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v27,v28,v31,v36,v37,v39)
        for v40 = 1:v23
            v16[v40] <<Finch.initwrite(0.0)>>= (v0[v40] / v1[v40])
        end
        for v41 = 1:v25
            v17[v41] <<Finch.initwrite(false)>>= (abs((v2[v41] - v16[v41])) > (0.0001 * abs(v2[v41])))
        end
        for v42 = 1:v36
            if v17[v42]
                v2[v42] := v16[v42]
            end
        end
        v18 .= false
        for v43 = 1:v36
            if !isequal(v17[v43],false)
                for v44 = 1:v27
                    v18[v44] |= Finch.and(v17[v43],v3[v44,v43])
                end
            end
        end
        v19 .= 0.0
        for v45 = 1:v28
            if !isequal(v16[v45],0.0)
                for v46 = 1:v37
                    v19[v46] += (ifelse(v18[v46],1,0) * v4[v46,v45] * v16[v45])
                end
            end
        end
        for v47 = 1:v37
            v20[v47] <<Finch.initwrite(0.0)>>= ifelse(v18[v47],v19[v47],v5[v47])
        end
        for v48 = 1:v39
            v0[v48] <<Finch.initwrite(0.0)>>= (v20[v48] + v6[])
        end
        v21 .= 0.0
        for v49 = 1:v31
            v21[] += abs((v7[v49] - v0[v49]))
        end
        v7 .= 0.0
        for v50 = 1:v23
            v7[v50] <<Finch.initwrite(0.0)>>= v0[v50]
        end
        v8[] += 1
        v22[] <<Finch.initwrite(false)>>= Finch.and((v8[] < v9[]),(v21[] > v10[]))
        return v11,v12,v13,v14,v3,v17,v18,v22,v0,v20,v2,v4,v15,v8,v9,v7,v6,v10
    end
end)

# block kernel 8
# arguments: #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_1521a9ef826f4ac29b5929f5fd128729(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= (v0[v38] / v1[v38])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#35278_nnz#35299 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#35278_use_dense#35297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#35278_to_sparse#35298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_to_sparse#35298, ##active#35278_use_dense#35297, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_15de2e63daaf4ffa91bbf89c711c8f51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v37)
        for v38 = 1:v23
            v19[v38] <<Finch.initwrite(false)>>= (abs((v0[v38] - v1[v38])) > (0.0001 * abs(v0[v38])))
        end
        v20 .= 0
        for v39 = 1:v37
            v20[] += !isequal(v19[v39],false)
        end
        v21[] <<Finch.initwrite(false)>>= (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v22,v21,v5,v6,v7,v8,v9,v19,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 10
# arguments: #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_use_dense#35297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_use_dense#35297, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_848624ba748342a0ac8f587be0094403(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            if !isequal(v0[v36],false)
                v20[v36] <<Finch.initwrite(false)>>= v0[v36]
            end
        end
        return v1,v2,v20,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
    Finch.@finch_kernel function kernel_7942400b9d3d42cb8f8f5bfc7f1db7b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v35 = 1:v20
            if !isequal((abs((v0[v35] - v1[v35])) > (0.0001 * abs(v0[v35]))),false)
                v19[v35] <<Finch.initwrite(false)>>= (abs((v0[v35] - v1[v35])) > (0.0001 * abs(v0[v35])))
            end
        end
        return v2,v3,v19,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 12
# arguments: ##active#35278_stored#35300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#35278_use_dense#35297 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_use_dense#35297, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a9b936363d9f47809361ecf1db9143b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v21,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 13
# arguments: ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_use_dense#35297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_use_dense#35297, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_40523b1fcae54747b5c888d0fa220ab0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 14
# arguments: ##active#35278_use_dense#35297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active#35278_use_dense#35297, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_49171397309a401faafaa67da3c06d6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v21,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 15
# arguments: #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_62ebdbc02171470399841963f59a29eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 16
# arguments: #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_nnz#35291 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_to_sparse#35290 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_to_sparse#35290, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v25 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_7d833070b63b46f891bb87b86dea59a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
        v19 .= false
        for v38 = 1:v23
            if !isequal(v0[v38],false)
                for v39 = 1:v25
                    v19[v39] |= Finch.and(v0[v38],v1[v39,v38])
                end
            end
        end
        v20 .= 0
        for v40 = 1:v37
            v20[] += !isequal(v19[v40],false)
        end
        v21[] <<Finch.initwrite(false)>>= (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v5,v6,v22,v21,v7,v1,v8,v0,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_8a7199ebd61e49b3a862dce0ba7d64fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            if !isequal(v0[v36],false)
                v20[v36] <<Finch.initwrite(false)>>= v0[v36]
            end
        end
        return v1,v2,v3,v4,v20,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 18
# arguments: #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_c85c6037febc42f49478da82453524fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v35 = 1:v20
            if !isequal(v0[v35],false)
                for v36 = 1:v22
                    if !isequal(Finch.and(v0[v35],v1[v36,v35]),false)
                        v19[v36] |= Finch.and(v0[v35],v1[v36,v35])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v19,v6,v1,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 19
# arguments: ##active_result#35283_stored#35292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa457562e28f4a3d9a10c4d2f08ff157(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v21,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 20
# arguments: ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_c7166d0c193b401ea56c01a15d83139a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v20,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_5e0c8ec760e04adc844f839e74e78a5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 22
# arguments: ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_nnz#35291 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_to_sparse#35290 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_to_sparse#35290, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v25 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_cb029ffef6be4e709842d968c273c64f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
        v19 .= false
        for v38 = 1:v23
            if !isequal(v0[v38],false)
                for v39 = 1:v25
                    v19[v39] |= Finch.and(v0[v38],v1[v39,v38])
                end
            end
        end
        v20 .= 0
        for v40 = 1:v37
            v20[] += !isequal(v19[v40],false)
        end
        v21[] <<Finch.initwrite(false)>>= (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v0,v4,v5,v22,v21,v6,v1,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 23
# arguments: #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_8a7199ebd61e49b3a862dce0ba7d64fb

# block kernel 24
# arguments: ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_0f95238b8a8049ee8c77f5689e8c2472(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v35 = 1:v20
            if !isequal(v0[v35],false)
                for v36 = 1:v22
                    if !isequal(Finch.and(v0[v35],v1[v36,v35]),false)
                        v19[v36] |= Finch.and(v0[v35],v1[v36,v35])
                    end
                end
            end
        end
        return v2,v3,v0,v4,v19,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 25
# arguments: ##active_result#35283_stored#35292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_aa457562e28f4a3d9a10c4d2f08ff157

# block kernel 26
# arguments: ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_c7166d0c193b401ea56c01a15d83139a

# block kernel 27
# arguments: ##active_result#35283_use_dense#35289 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, ##active_result#35283_use_dense#35289, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a85ed5e1b4bf441a9482977f00c598be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v21,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 28
# arguments: #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#35305 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#35306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#35307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #push_pull_condition#35307, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_391d4f83aa114f46a4914ea69eb339c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v22[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v2,v6,v7,v8,v9,v10,v1,v11,v5,v12,v0,v13,v23,v14,v4,v15,v16,v17,v18,v19,v20,v3
    end
end)

# block kernel 29
# arguments: #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#36978 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #new_rank_new#35280, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.ShortCircuitScalar{0.0, Float64}()
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_a8fbd06af6c34b6abf7610c74acf0b95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v21 .= 0.0
        for v39 = 1:v23
            if !isequal(v0[v39],false)
                v22 .= 0.0
                for v40 = 1:v25
                    v22[] += (ifelse(v0[v39],1,0) * v1[v40,v39] * v2[v40])
                end
                v21[v39] += v22[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v0,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 30
# arguments: #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #new_rank_new#35280, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_a0a0a1c6f10b4bd38cac55f39c0f2601(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        for v38 = 1:v23
            if !isequal(v2[v38],0.0)
                for v39 = 1:v22
                    v21[v39] += (ifelse(v0[v39],1,0) * v1[v39,v38] * v2[v38])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v21,v14,v1,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 31
# arguments: #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#35281 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_merged#35281, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_60b0dd7ec9134984952d69c949a6ce37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 32
# arguments: ###active_result#35283_alt#35286_stored#35309 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#35312 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#35313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#35314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #push_pull_condition#35314, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d7310d625ad943e3be346d987d27197c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v23[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v6,v2,v7,v8,v9,v10,v1,v11,v5,v12,v13,v14,v24,v15,v4,v16,v17,v18,v19,v20,v21,v3
    end
end)

# block kernel 33
# arguments: ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#37231 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #new_rank_new#35280, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.ShortCircuitScalar{0.0, Float64}()
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_cb3e6835ebb940908a4fe6e7205a96d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v21 .= 0.0
        for v39 = 1:v23
            if !isequal(v0[v39],false)
                v22 .= 0.0
                for v40 = 1:v25
                    v22[] += (ifelse(v0[v39],1,0) * v1[v40,v39] * v2[v40])
                end
                v21[v39] += v22[]
            end
        end
        return v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 34
# arguments: ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_last#35279, #new_rank_new#35280, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_0ca012d482d6415b94481ae85abf4bc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        for v38 = 1:v23
            if !isequal(v2[v38],0.0)
                for v39 = 1:v22
                    v21[v39] += (ifelse(v0[Finch.follow(v39)],1,0) * v1[v39,v38] * v2[v38])
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v21,v14,v1,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 35
# arguments: ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#35280 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#35281 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #new_rank_merged#35281, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_6dc2354612fa4b89a9779ad8e0b4898b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 36
# arguments: #new_rank_merged#35281 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35302_stored#35303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#35308_stored#35310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#35278_alt#35294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#35283_alt#35286 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#35302 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#35282 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#35304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#35278 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#35283 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#35277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#35279 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#35268 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#35276 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#35302_stored#35303, ##G_T#35308_stored#35310, ##active#35278_alt#35294, ##active#35278_in_dense#35296, ##active_result#35283_alt#35286, ##active_result#35283_in_dense#35288, #G_T#35302, #G_nonfill#35282, #G_stored#35304, #active#35278, #active_result#35283, #condition#35276, #new_rank#35268, #new_rank_last#35279, #weight_prev#35277, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_6b4fc63fc6214592816227bd859842c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v39)
        v20 .= 0.0
        for v40 = 1:v24
            v20[v40] <<Finch.initwrite(0.0)>>= v0[v40]
        end
        for v41 = 1:v24
            v21[v41] <<Finch.initwrite(0.0)>>= (v0[v41] + v1[])
        end
        v22 .= 0.0
        for v42 = 1:v25
            v22[] += abs((v2[v42] - v21[v42]))
        end
        v2 .= 0.0
        for v43 = 1:v39
            v2[v43] <<Finch.initwrite(0.0)>>= v21[v43]
        end
        v3[] += 1
        v23[] <<Finch.initwrite(false)>>= Finch.and((v3[] < v4[]),(v22[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v21,v20,v17,v18,v19,v3,v4,v2,v1,v5
    end
end)

# block kernel 37
# arguments: ##active_result#35283_in_dense#35288 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#35283_in_alt#35293 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#35278_in_dense#35296, ##active_result#35283_in_alt#35293, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6ba35659a683463ab2ff5d13af62f68b(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 38
# arguments: ##active#35278_in_dense#35296 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#35278_in_alt#35301 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#35278_in_alt#35301, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b87078bcd201424d8ba14c0fada2daf7(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_35270, rank, degree, _degree_35266, teleport, _rank_35267, rank_diff, iter, _condition_35276, weight, _weight_prev_35277, _init_arg_35285, _active_35278, new_rank, _new_rank_35268, _init_arg_35284, _new_rank_last_35279, _active_result_35283, _G_nonfill_35282, _init_arg_35287, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _init_arg_35295, __active_35278_alt_35294, __active_35278_in_dense_35296, _new_rank_new_35280, _new_rank_merged_35281, _G_T_35302, _G_stored_35304, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_nnz_35299, __active_35278_use_dense_35297, __active_35278_to_sparse_35298, __active_35278_stored_35300, __active_result_35283_nnz_35291, __active_result_35283_use_dense_35289, __active_result_35283_to_sparse_35290, __active_result_35283_stored_35292, _push_pull_cost_35305, _push_pull_cost_35306, _push_pull_condition_35307, _short_circuit_36978, ___active_result_35283_alt_35286_stored_35309, _push_pull_cost_35312, _push_pull_cost_35313, _push_pull_condition_35314, _short_circuit_37231, __active_result_35283_in_alt_35293, __active_35278_in_alt_35301
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_35270 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_35270, G, damping, max_iter, tolerance, ) = kernel_55306c4577fd48a6bd06f7a4f0acd8c0(G, damping, max_iter, tolerance, _init_arg_35270)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_35270[]))), Int(_init_arg_35270[])))
    _init_arg_35270 = glam_release!(_init_arg_35270, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_35266 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_35267 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_35276 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_35276, _degree_35266, _rank_35267, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_3f5127be91844ac69c266866dc526005(G, damping, rank, max_iter, tolerance, degree, _degree_35266, teleport, _rank_35267, rank_diff, iter, _condition_35276, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_35266, 0), finch_size(_rank_35267, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_35276[]
        _condition_35276 = glam_release!(_condition_35276, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_35267, 0), ))
        _weight_prev_35277 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_35267, 0), ))
        _init_arg_35285 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_35266, _init_arg_35285, _rank_35267, _weight_prev_35277, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_0553f7531d744895a454a2666b5e801c(_rank_35267, _degree_35266, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_35277, _init_arg_35285, finch_size(_rank_35267, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_35278 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_35285[]))), Int(_init_arg_35285[])))
        _init_arg_35285 = glam_release!(_init_arg_35285, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_35268 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_35276 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_35284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_35278, _condition_35276, _degree_35266, _init_arg_35284, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_17ab8b209f884ce6b0d46a07d415a465(G, weight, teleport, _rank_35267, iter, max_iter, tolerance, _active_35278, _degree_35266, _weight_prev_35277, degree, new_rank, _new_rank_35268, rank_diff, rank, _condition_35276, _init_arg_35284, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_35267, 0), finch_size(new_rank, 0), finch_size(_new_rank_35268, 0))
        _rank_35267 = glam_release!(_rank_35267, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_35283 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_35284[]))), Int(_init_arg_35284[])))
        _init_arg_35284 = glam_release!(_init_arg_35284, glam_args)
        _G_nonfill_35282 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _init_arg_35287 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_G_nonfill_35282, _active_35278, _condition_35276, _degree_35266, _init_arg_35287, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_76884abe1e33433cb7f5d9ed8272a3fb(G, _active_result_35283, _active_35278, _condition_35276, _degree_35266, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_35282, _init_arg_35287, finch_size(G, 0), finch_size(G, 1))
        _active_result_35283 = glam_release!(_active_result_35283, glam_args)
        __active_result_35283_alt_35286 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_35287[]))), Int(_init_arg_35287[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_35287[])), Finch.PlusOneVector(Int64[])))
        _init_arg_35287 = glam_release!(_init_arg_35287, glam_args)
        __active_result_35283_in_dense_35288 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_35295 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _condition_35276, _degree_35266, _init_arg_35295, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a26e50f331b0409e872a1623f8d5dead(_active_35278, __active_result_35283_alt_35286, _G_nonfill_35282, _condition_35276, _degree_35266, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_35283_in_dense_35288, _init_arg_35295)
        _active_35278 = glam_release!(_active_35278, glam_args)
        __active_35278_alt_35294 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_35295[]))), Int(_init_arg_35295[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_35295[])), Finch.PlusOneVector(Int64[])))
        _init_arg_35295 = glam_release!(_init_arg_35295, glam_args)
        __active_35278_in_dense_35296 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _condition_35276, _degree_35266, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_3679203cfcc44495a35f7f49ad891979(__active_35278_alt_35294, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _condition_35276, _degree_35266, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, __active_35278_in_dense_35296)
        while _condition_35276[]
            _condition_35276 = glam_release!(_condition_35276, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_35268, 0), ))
            _active_35278 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_35268, 0), ))
            _active_result_35283 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_35268, 0), ))
            _new_rank_new_35280 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_35268, 0), ))
            _new_rank_merged_35281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_35268, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_35276 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_35279, glam_args)
            (__active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _active_35278, _active_result_35283, _condition_35276, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5823c92a00ca454295d1bdf791570f1f(_new_rank_35268, _degree_35266, _weight_prev_35277, _G_nonfill_35282, G, _new_rank_last_35279, teleport, rank, iter, max_iter, tolerance, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, degree, weight, _active_35278, _active_result_35283, _new_rank_new_35280, _new_rank_merged_35281, rank_diff, _condition_35276, finch_size(_new_rank_35268, 0), finch_size(_weight_prev_35277, 0), finch_size(_G_nonfill_35282, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_35278, 0), finch_size(_active_result_35283, 0), finch_size(_new_rank_merged_35281, 0))
            _degree_35266 = glam_release!(_degree_35266, glam_args)
            _new_rank_new_35280 = glam_release!(_new_rank_new_35280, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            _G_T_35302 = glam_transpose(G, (1, 0,))
            _G_stored_35304 = glam_dimension_size(G, 1)
            __G_T_35302_stored_35303 = glam_dimension_size(_G_T_35302, 1)
            __G_T_35308_stored_35310 = glam_dimension_size(_G_T_35302, 1)
            while _condition_35276[]
                _condition_35276 = glam_release!(_condition_35276, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_35268, 0), ))
                (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1521a9ef826f4ac29b5929f5fd128729(_new_rank_35268, degree, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_35268, 0))
                _new_rank_35268 = glam_release!(_new_rank_35268, glam_args)
                if __active_35278_in_dense_35296[]
                    __active_35278_in_dense_35296 = glam_release!(__active_35278_in_dense_35296, glam_args)
                    _active_35278 = glam_release!(_active_35278, glam_args)
                    _active_35278 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_35277, 0), ))
                    __active_35278_nnz_35299 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_35278_use_dense_35297 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_35278_to_sparse_35298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_to_sparse_35298, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_15de2e63daaf4ffa91bbf89c711c8f51(_weight_prev_35277, weight, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_result_35283, _new_rank_last_35279, G, degree, iter, max_iter, rank, teleport, tolerance, _active_35278, __active_35278_nnz_35299, __active_35278_use_dense_35297, __active_35278_to_sparse_35298, finch_size(_weight_prev_35277, 0), finch_size(_active_35278, 0))
                    __active_35278_nnz_35299 = glam_release!(__active_35278_nnz_35299, glam_args)
                    if __active_35278_to_sparse_35298[]
                        __active_35278_to_sparse_35298 = glam_release!(__active_35278_to_sparse_35298, glam_args)
                        __active_35278_alt_35294 = glam_release!(__active_35278_alt_35294, glam_args)
                        __active_35278_alt_35294 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_35278, 0), ))
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_848624ba748342a0ac8f587be0094403(_active_35278, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_35278_alt_35294, finch_size(_active_35278, 0))
                    else
                        __active_35278_to_sparse_35298 = glam_release!(__active_35278_to_sparse_35298, glam_args)
                    end
                else
                    __active_35278_in_dense_35296 = glam_release!(__active_35278_in_dense_35296, glam_args)
                    __active_35278_alt_35294 = glam_release!(__active_35278_alt_35294, glam_args)
                    __active_35278_alt_35294 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_weight_prev_35277, 0), ))
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7942400b9d3d42cb8f8f5bfc7f1db7b5(_weight_prev_35277, weight, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, G, degree, iter, max_iter, rank, teleport, tolerance, __active_35278_alt_35294, finch_size(_weight_prev_35277, 0))
                    __active_35278_stored_35300 = glam_dimension_size(__active_35278_alt_35294, 0)
                    __active_35278_use_dense_35297 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a9b936363d9f47809361ecf1db9143b6(__active_35278_stored_35300, __active_35278_alt_35294, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_35278_use_dense_35297)
                    __active_35278_stored_35300 = glam_release!(__active_35278_stored_35300, glam_args)
                    if __active_35278_use_dense_35297[]
                        _active_35278 = glam_release!(_active_35278, glam_args)
                        _active_35278 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_35278_alt_35294, 0), ))
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_40523b1fcae54747b5c888d0fa220ab0(__active_35278_alt_35294, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_35278, finch_size(__active_35278_alt_35294, 0))
                    end
                end
                __active_35278_in_dense_35296 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_35278_use_dense_35297, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_49171397309a401faafaa67da3c06d6f(__active_35278_use_dense_35297, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_35278_in_dense_35296)
                if __active_35278_use_dense_35297[]
                    __active_35278_use_dense_35297 = glam_release!(__active_35278_use_dense_35297, glam_args)
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_62ebdbc02171470399841963f59a29eb(_active_35278, weight, _weight_prev_35277, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_result_35283, _new_rank_last_35279, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_35278, 0))
                    if __active_result_35283_in_dense_35288[]
                        __active_result_35283_in_dense_35288 = glam_release!(__active_result_35283_in_dense_35288, glam_args)
                        _active_result_35283 = glam_release!(_active_result_35283, glam_args)
                        _active_result_35283 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_35282, 1), ))
                        __active_result_35283_nnz_35291 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_35283_use_dense_35289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_35283_to_sparse_35290 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_to_sparse_35290, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7d833070b63b46f891bb87b86dea59a6(_active_35278, _G_nonfill_35282, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, _G_T_35302, _G_stored_35304, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_35283, __active_result_35283_nnz_35291, __active_result_35283_use_dense_35289, __active_result_35283_to_sparse_35290, finch_size(_active_35278, 0), finch_size(_G_nonfill_35282, 1), finch_size(_active_result_35283, 0))
                        __active_result_35283_nnz_35291 = glam_release!(__active_result_35283_nnz_35291, glam_args)
                        if __active_result_35283_to_sparse_35290[]
                            __active_result_35283_to_sparse_35290 = glam_release!(__active_result_35283_to_sparse_35290, glam_args)
                            __active_result_35283_alt_35286 = glam_release!(__active_result_35283_alt_35286, glam_args)
                            __active_result_35283_alt_35286 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_35283, 0), ))
                            (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8a7199ebd61e49b3a862dce0ba7d64fb(_active_result_35283, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_alt_35286, finch_size(_active_result_35283, 0))
                        else
                            __active_result_35283_to_sparse_35290 = glam_release!(__active_result_35283_to_sparse_35290, glam_args)
                        end
                    else
                        __active_result_35283_in_dense_35288 = glam_release!(__active_result_35283_in_dense_35288, glam_args)
                        __active_result_35283_alt_35286 = glam_release!(__active_result_35283_alt_35286, glam_args)
                        __active_result_35283_alt_35286 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_35282, 1), ))
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c85c6037febc42f49478da82453524fa(_active_35278, _G_nonfill_35282, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, _G_T_35302, _G_stored_35304, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_alt_35286, finch_size(_active_35278, 0), finch_size(_G_nonfill_35282, 1))
                        __active_result_35283_stored_35292 = glam_dimension_size(__active_result_35283_alt_35286, 0)
                        __active_result_35283_use_dense_35289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_aa457562e28f4a3d9a10c4d2f08ff157(__active_result_35283_stored_35292, __active_result_35283_alt_35286, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_use_dense_35289)
                        __active_result_35283_stored_35292 = glam_release!(__active_result_35283_stored_35292, glam_args)
                        if __active_result_35283_use_dense_35289[]
                            _active_result_35283 = glam_release!(_active_result_35283, glam_args)
                            _active_result_35283 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_35283_alt_35286, 0), ))
                            (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c7166d0c193b401ea56c01a15d83139a(__active_result_35283_alt_35286, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_35283, finch_size(__active_result_35283_alt_35286, 0))
                        end
                    end
                else
                    __active_35278_use_dense_35297 = glam_release!(__active_35278_use_dense_35297, glam_args)
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5e0c8ec760e04adc844f839e74e78a5a(__active_35278_alt_35294, weight, _weight_prev_35277, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_35278_alt_35294, 0))
                    if __active_result_35283_in_dense_35288[]
                        __active_result_35283_in_dense_35288 = glam_release!(__active_result_35283_in_dense_35288, glam_args)
                        _active_result_35283 = glam_release!(_active_result_35283, glam_args)
                        _active_result_35283 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_35282, 1), ))
                        __active_result_35283_nnz_35291 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_35283_use_dense_35289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_35283_to_sparse_35290 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_to_sparse_35290, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_cb029ffef6be4e709842d968c273c64f(__active_35278_alt_35294, _G_nonfill_35282, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_in_dense_35296, __active_result_35283_alt_35286, _G_T_35302, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_35283, __active_result_35283_nnz_35291, __active_result_35283_use_dense_35289, __active_result_35283_to_sparse_35290, finch_size(__active_35278_alt_35294, 0), finch_size(_G_nonfill_35282, 1), finch_size(_active_result_35283, 0))
                        __active_result_35283_nnz_35291 = glam_release!(__active_result_35283_nnz_35291, glam_args)
                        if __active_result_35283_to_sparse_35290[]
                            __active_result_35283_to_sparse_35290 = glam_release!(__active_result_35283_to_sparse_35290, glam_args)
                            __active_result_35283_alt_35286 = glam_release!(__active_result_35283_alt_35286, glam_args)
                            __active_result_35283_alt_35286 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_35283, 0), ))
                            (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8a7199ebd61e49b3a862dce0ba7d64fb(_active_result_35283, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_alt_35286, finch_size(_active_result_35283, 0))
                        else
                            __active_result_35283_to_sparse_35290 = glam_release!(__active_result_35283_to_sparse_35290, glam_args)
                        end
                    else
                        __active_result_35283_in_dense_35288 = glam_release!(__active_result_35283_in_dense_35288, glam_args)
                        __active_result_35283_alt_35286 = glam_release!(__active_result_35283_alt_35286, glam_args)
                        __active_result_35283_alt_35286 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_35282, 1), ))
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0f95238b8a8049ee8c77f5689e8c2472(__active_35278_alt_35294, _G_nonfill_35282, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_in_dense_35296, _G_T_35302, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_alt_35286, finch_size(__active_35278_alt_35294, 0), finch_size(_G_nonfill_35282, 1))
                        __active_result_35283_stored_35292 = glam_dimension_size(__active_result_35283_alt_35286, 0)
                        __active_result_35283_use_dense_35289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_aa457562e28f4a3d9a10c4d2f08ff157(__active_result_35283_stored_35292, __active_result_35283_alt_35286, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_use_dense_35289)
                        __active_result_35283_stored_35292 = glam_release!(__active_result_35283_stored_35292, glam_args)
                        if __active_result_35283_use_dense_35289[]
                            _active_result_35283 = glam_release!(_active_result_35283, glam_args)
                            _active_result_35283 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_35283_alt_35286, 0), ))
                            (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c7166d0c193b401ea56c01a15d83139a(__active_result_35283_alt_35286, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_35283, finch_size(__active_result_35283_alt_35286, 0))
                        end
                    end
                end
                __active_result_35283_in_dense_35288 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, __active_result_35283_use_dense_35289, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a85ed5e1b4bf441a9482977f00c598be(__active_result_35283_use_dense_35289, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_35283_in_dense_35288)
                if __active_result_35283_use_dense_35289[]
                    __active_result_35283_use_dense_35289 = glam_release!(__active_result_35283_use_dense_35289, glam_args)
                    _push_pull_cost_35305 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_35306 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_35307 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _push_pull_condition_35307, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_391d4f83aa114f46a4914ea69eb339c8(_active_result_35283, _G_T_35302, __G_T_35302_stored_35303, weight, G, _G_stored_35304, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _active_35278, _new_rank_last_35279, _weight_prev_35277, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_35305, _push_pull_cost_35306, _push_pull_condition_35307)
                    _push_pull_cost_35305 = glam_release!(_push_pull_cost_35305, glam_args)
                    _push_pull_cost_35306 = glam_release!(_push_pull_cost_35306, glam_args)
                    if _push_pull_condition_35307[]
                        _push_pull_condition_35307 = glam_release!(_push_pull_condition_35307, glam_args)
                        _new_rank_new_35280 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_35283, 0), ))
                        _short_circuit_36978 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _new_rank_new_35280, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a8fbd06af6c34b6abf7610c74acf0b95(_active_result_35283, _G_T_35302, weight, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_35280, _short_circuit_36978, finch_size(_active_result_35283, 0), finch_size(_G_T_35302, 1))
                        _short_circuit_36978 = glam_release!(_short_circuit_36978, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_35307 = glam_release!(_push_pull_condition_35307, glam_args)
                        _new_rank_new_35280 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_35283, 0), ))
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _new_rank_new_35280, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a0a0a1c6f10b4bd38cac55f39c0f2601(_active_result_35283, G, weight, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _new_rank_last_35279, _weight_prev_35277, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_35280, finch_size(_active_result_35283, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_35281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_35283, 0), ))
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_merged_35281, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_60b0dd7ec9134984952d69c949a6ce37(_active_result_35283, _new_rank_new_35280, _new_rank_last_35279, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_35281, finch_size(_active_result_35283, 0))
                    _new_rank_last_35279 = glam_release!(_new_rank_last_35279, glam_args)
                    _new_rank_new_35280 = glam_release!(_new_rank_new_35280, glam_args)
                else
                    __active_result_35283_use_dense_35289 = glam_release!(__active_result_35283_use_dense_35289, glam_args)
                    ___active_result_35283_alt_35286_stored_35309 = glam_dimension_size(__active_result_35283_alt_35286, 0)
                    _push_pull_cost_35312 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_35313 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_35314 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _push_pull_condition_35314, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d7310d625ad943e3be346d987d27197c(___active_result_35283_alt_35286_stored_35309, _G_T_35302, __G_T_35308_stored_35310, weight, G, _G_stored_35304, __G_T_35302_stored_35303, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_nonfill_35282, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_35312, _push_pull_cost_35313, _push_pull_condition_35314)
                    ___active_result_35283_alt_35286_stored_35309 = glam_release!(___active_result_35283_alt_35286_stored_35309, glam_args)
                    _push_pull_cost_35312 = glam_release!(_push_pull_cost_35312, glam_args)
                    _push_pull_cost_35313 = glam_release!(_push_pull_cost_35313, glam_args)
                    if _push_pull_condition_35314[]
                        _push_pull_condition_35314 = glam_release!(_push_pull_condition_35314, glam_args)
                        _new_rank_new_35280 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_35283_alt_35286, 0), ))
                        _short_circuit_37231 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _new_rank_new_35280, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_cb3e6835ebb940908a4fe6e7205a96d1(__active_result_35283_alt_35286, _G_T_35302, weight, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_in_dense_35288, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_35280, _short_circuit_37231, finch_size(__active_result_35283_alt_35286, 0), finch_size(_G_T_35302, 1))
                        _short_circuit_37231 = glam_release!(_short_circuit_37231, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_35314 = glam_release!(_push_pull_condition_35314, glam_args)
                        _new_rank_new_35280 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_35283_alt_35286, 0), ))
                        (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _new_rank_new_35280, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_0ca012d482d6415b94481ae85abf4bc1(__active_result_35283_alt_35286, G, weight, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_last_35279, _weight_prev_35277, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_35280, finch_size(__active_result_35283_alt_35286, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_35281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_35283_alt_35286, 0), ))
                    (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _new_rank_merged_35281, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_6dc2354612fa4b89a9779ad8e0b4898b(__active_result_35283_alt_35286, _new_rank_new_35280, _new_rank_last_35279, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_35281, finch_size(__active_result_35283_alt_35286, 0))
                    _new_rank_last_35279 = glam_release!(_new_rank_last_35279, glam_args)
                    _new_rank_new_35280 = glam_release!(_new_rank_new_35280, glam_args)
                end
                _new_rank_last_35279 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_35281, 0), ))
                _new_rank_35268 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_35281, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_35276 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _condition_35276, _new_rank_35268, _new_rank_last_35279, _weight_prev_35277, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_6b4fc63fc6214592816227bd859842c9(_new_rank_merged_35281, teleport, rank, iter, max_iter, tolerance, __G_T_35302_stored_35303, __G_T_35308_stored_35310, __active_35278_alt_35294, __active_35278_in_dense_35296, __active_result_35283_alt_35286, __active_result_35283_in_dense_35288, _G_T_35302, _G_nonfill_35282, _G_stored_35304, _active_35278, _active_result_35283, _weight_prev_35277, G, degree, _new_rank_last_35279, _new_rank_35268, rank_diff, _condition_35276, finch_size(_new_rank_merged_35281, 0), finch_size(rank, 0), finch_size(_new_rank_35268, 0))
                _new_rank_merged_35281 = glam_release!(_new_rank_merged_35281, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_35276 = glam_release!(_condition_35276, glam_args)
            break
        end
        _condition_35276 = glam_release!(_condition_35276, glam_args)
        __active_result_35283_in_alt_35293 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_35278_in_dense_35296, __active_result_35283_in_alt_35293, rank, ) = kernel_6ba35659a683463ab2ff5d13af62f68b(__active_result_35283_in_dense_35288, __active_35278_in_dense_35296, rank, __active_result_35283_in_alt_35293)
        __active_35278_alt_35294 = glam_release!(__active_35278_alt_35294, glam_args)
        __active_result_35283_alt_35286 = glam_release!(__active_result_35283_alt_35286, glam_args)
        __active_result_35283_in_dense_35288 = glam_release!(__active_result_35283_in_dense_35288, glam_args)
        _G_nonfill_35282 = glam_release!(_G_nonfill_35282, glam_args)
        _active_35278 = glam_release!(_active_35278, glam_args)
        _active_result_35283 = glam_release!(_active_result_35283, glam_args)
        _degree_35266 = glam_release!(_degree_35266, glam_args)
        _new_rank_35268 = glam_release!(_new_rank_35268, glam_args)
        _new_rank_last_35279 = glam_release!(_new_rank_last_35279, glam_args)
        _weight_prev_35277 = glam_release!(_weight_prev_35277, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_35283_in_alt_35293[]
            __active_result_35283_in_alt_35293 = glam_release!(__active_result_35283_in_alt_35293, glam_args)
        else
            __active_result_35283_in_alt_35293 = glam_release!(__active_result_35283_in_alt_35293, glam_args)
        end
        __active_35278_in_alt_35301 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_35278_in_alt_35301, rank, ) = kernel_b87078bcd201424d8ba14c0fada2daf7(__active_35278_in_dense_35296, rank, __active_35278_in_alt_35301)
        __active_35278_in_dense_35296 = glam_release!(__active_35278_in_dense_35296, glam_args)
        if __active_35278_in_alt_35301[]
            __active_35278_in_alt_35301 = glam_release!(__active_35278_in_alt_35301, glam_args)
        else
            __active_35278_in_alt_35301 = glam_release!(__active_35278_in_alt_35301, glam_args)
        end
        break
    end
    _condition_35276 = glam_release!(_condition_35276, glam_args)
    return (rank, )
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
