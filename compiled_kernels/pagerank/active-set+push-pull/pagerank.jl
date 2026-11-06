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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#22243 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#22243, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_09d58e6e637549bca37f0d71f77eca91(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#22241 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22249, #degree#22240, #rank#22241, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3939db2c987f46c697e331aacb458656(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v16,v17)
        for v18 = 1:v12
            v6[v18] := (max(v0[v18],1) / v1[])
        end
        v0 .= 0.0
        for v19 = 1:v16
            v0[v19] <<Finch.initwrite(0.0)>>= v6[v19]
        end
        v7[] := ((1.0 - v1[]) / finch_size(v2,0))
        for v20 = 1:v15
            v3[v20] := 1.0
        end
        for v21 = 1:v15
            v8[v21] := (v3[v21] / finch_size(v2,0))
        end
        v3 .= 0.0
        for v22 = 1:v17
            v3[v22] <<Finch.initwrite(0.0)>>= v8[v22]
        end
        v9[] := 1.0
        v10[] := 0
        v11[] := Finch.and((v10[] < v4[]),(v9[] > v5[]))
        return v11,v6,v8,v2,v0,v10,v4,v3,v7,v5
    end
end)

# block kernel 2
# arguments: #rank#22241 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#22258 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#22240, #init_arg#22258, #rank#22241, #weight_prev#22250, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_3fca7955a2ff4624b2a221a8d624a59a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        for v18 = 1:v11
            v8[v18] := (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10[] := finch_size(v8,0)
        return v1,v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#22241 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22257 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#22251, #condition#22249, #degree#22240, #init_arg#22257, #new_rank#22242, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_5c55e499497c4cc88fe7d4e4a9255624(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
        v11 .= 0.0
        for v28 = 1:v17
            if !isequal(v1[v28],0.0)
                for v29 = 1:v18
                    v11[v29] += (v0[v29,v28] * v1[v28])
                end
            end
        end
        for v30 = 1:v25
            v12[v30] := (v11[v30] + v2[])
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
        v15[] := Finch.and((v4[] < v5[]),(v13[] > v6[]))
        v16[] := finch_size(v12,0)
        return v7,v15,v8,v16,v12,v11,v9,v0,v10,v4,v5,v14,v2,v6
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#22260 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_nonfill#22255, #active#22251, #condition#22249, #degree#22240, #init_arg#22260, #new_rank#22242, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_853df0d1b6c64e908b0c2ee353a46681(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= false
        for v28 = 1:v16
            for v29 = 1:v17
                if !isequal(!isequal(v0[v29,v28],0),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],0)
                end
            end
        end
        v15[] := finch_size(v1,0)
        return v14,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22268 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_nonfill#22255, #condition#22249, #degree#22240, #init_arg#22268, #new_rank#22242, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_89fd5b7127b54a97ad6840c24aecfdb8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := true
        v16[] := finch_size(v0,0)
        return v1,v15,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 6
# arguments: ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_nonfill#22255, #condition#22249, #degree#22240, #new_rank#22242, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_e306d4f16e204ee98848de11d1b2f288(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#22240 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#22254 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_nonfill#22255, #active#22251, #active_result#22256, #condition#22249, #new_rank#22242, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_0bfb62c0118c4c469469b0b2778bcb50(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v27,v28,v31,v36,v37,v39)
        for v40 = 1:v23
            v16[v40] := (v0[v40] / v1[v40])
        end
        for v41 = 1:v25
            v17[v41] := (abs((v2[v41] - v16[v41])) > (0.0001 * abs(v2[v41])))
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
            v20[v47] := ifelse(v18[v47],v19[v47],v5[v47])
        end
        for v48 = 1:v39
            v0[v48] := (v20[v48] + v6[])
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
        v22[] := Finch.and((v8[] < v9[]),(v21[] > v10[]))
        return v11,v12,v13,v14,v3,v17,v18,v22,v0,v20,v2,v4,v15,v8,v9,v7,v6,v10
    end
end)

# block kernel 8
# arguments: #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_1b90d6f9e3aa4972850747a5a4cb333e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v38 = 1:v22
            v21[v38] := (v0[v38] / v1[v38])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#22251_nnz#22272 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22251_use_dense#22270 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22251_to_sparse#22271 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_to_sparse#22271, ##active#22251_use_dense#22270, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_aa96ba61cf8443989c9768de99e72424(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v37)
        for v38 = 1:v23
            v19[v38] := (abs((v0[v38] - v1[v38])) > (0.0001 * abs(v0[v38])))
        end
        v20 .= 0
        for v39 = 1:v37
            v20[] += !isequal(v19[v39],false)
        end
        v21[] := (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v22,v21,v5,v6,v7,v8,v9,v19,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 10
# arguments: #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_use_dense#22270 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_use_dense#22270, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_87843649a07440f1810397c55556451c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_b521b51b7204446f8e2fc97d93eb4902(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#22251_stored#22273 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22251_use_dense#22270 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_use_dense#22270, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_adfbc0086a1d4c3d930ea314a9453177(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v21,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 13
# arguments: ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_use_dense#22270 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_use_dense#22270, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_f15ef3269b9944539efadbd8b5f9600a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 14
# arguments: ##active#22251_use_dense#22270 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active#22251_use_dense#22270, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_1e58fb59a3164f8e9ac6c3907fc27a89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v21,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 15
# arguments: #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_6db57cd240d848acbeab5e829e97c8dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 16
# arguments: #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_nnz#22264 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_to_sparse#22263 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_to_sparse#22263, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5e571168e29f43c69bb2831e3fdb4fd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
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
        v21[] := (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v5,v6,v22,v21,v7,v1,v8,v0,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_7515f9d23e4b4c658373131241eb3b52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_96e1c0e10f3642a98fefabd714591e57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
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
# arguments: ##active_result#22256_stored#22265 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5727b8acaad54dada422d2b7e7a81746(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v21,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 20
# arguments: ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_3be64ab56bc5463f86d7a542ea66601e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v20,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_b5f096f98a5048c0a38518dc65c037a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 22
# arguments: ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_nnz#22264 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_to_sparse#22263 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_to_sparse#22263, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_349629ab48b1458ca9db5cfbae71131e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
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
        v21[] := (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v0,v4,v5,v22,v21,v6,v1,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 23
# arguments: #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_7515f9d23e4b4c658373131241eb3b52

# block kernel 24
# arguments: ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_860db14e34fe44d88056eeb6ce621397(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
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
# arguments: ##active_result#22256_stored#22265 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_5727b8acaad54dada422d2b7e7a81746

# block kernel 26
# arguments: ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_3be64ab56bc5463f86d7a542ea66601e

# block kernel 27
# arguments: ##active_result#22256_use_dense#22262 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, ##active_result#22256_use_dense#22262, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_1fea46503a5d4a86984ab0205ca5f284(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v21,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 28
# arguments: #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22280 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #push_pull_condition#22280, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_19fedcc6cdf34dd6a13c69cb9c8e24ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v22[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v23[] := (v21[] <= v22[])
        return v2,v6,v7,v8,v9,v10,v1,v11,v5,v12,v0,v13,v23,v14,v4,v15,v16,v17,v18,v19,v20,v3
    end
end)

# block kernel 29
# arguments: #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#23949 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #new_rank_new#22253, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_dc1da0625f5441249a867f0dd8feb4f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #new_rank_new#22253, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_ce997544c430402586100864a4e73039(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#22254 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_merged#22254, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_eedad7f2ae0048a5a46a6f002e17049f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v38 = 1:v22
            v21[v38] := ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 32
# arguments: ###active_result#22256_alt#22259_stored#22282 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22286 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22287 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #push_pull_condition#22287, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_ee88b92b56a04939ac532533eb79ced0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v23[] := (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v24[] := (v22[] <= v23[])
        return v6,v2,v7,v8,v9,v10,v1,v11,v5,v12,v13,v14,v24,v15,v4,v16,v17,v18,v19,v20,v21,v3
    end
end)

# block kernel 33
# arguments: ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#24202 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #new_rank_new#22253, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_0a6798a7eb9a491db96daa58b9b88e68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_last#22252, #new_rank_new#22253, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_2fdea99f7aeb44dbad2bb4ddceaa5cec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22253 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#22254 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #new_rank_merged#22254, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_dd9ca1ef8341436598367a6e9a94104f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 36
# arguments: #new_rank_merged#22254 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22275_stored#22276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22281_stored#22283 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22251_alt#22267 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#22256_alt#22259 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22275 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22255 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22251 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#22256 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#22250 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22252 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22242 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22249 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22275_stored#22276, ##G_T#22281_stored#22283, ##active#22251_alt#22267, ##active#22251_in_dense#22269, ##active_result#22256_alt#22259, ##active_result#22256_in_dense#22261, #G_T#22275, #G_nonfill#22255, #G_stored#22277, #active#22251, #active_result#22256, #condition#22249, #new_rank#22242, #new_rank_last#22252, #weight_prev#22250, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_150353568bfd47249fd2851bb9d6a480(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v39)
        v20 .= 0.0
        for v40 = 1:v24
            v20[v40] <<Finch.initwrite(0.0)>>= v0[v40]
        end
        for v41 = 1:v24
            v21[v41] := (v0[v41] + v1[])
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
        v23[] := Finch.and((v3[] < v4[]),(v22[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v21,v20,v17,v18,v19,v3,v4,v2,v1,v5
    end
end)

# block kernel 37
# arguments: ##active_result#22256_in_dense#22261 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#22256_in_alt#22266 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22251_in_dense#22269, ##active_result#22256_in_alt#22266, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dce4cef3cc8e4ba49d4f311869a0c084(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 38
# arguments: ##active#22251_in_dense#22269 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#22251_in_alt#22274 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22251_in_alt#22274, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_79d38f5f1a6b4ef9919958e625571afa(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_22243, rank, degree, _degree_22240, teleport, _rank_22241, rank_diff, iter, _condition_22249, weight, _weight_prev_22250, _init_arg_22258, _active_22251, new_rank, _new_rank_22242, _init_arg_22257, _new_rank_last_22252, _active_result_22256, _G_nonfill_22255, _init_arg_22260, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _init_arg_22268, __active_22251_alt_22267, __active_22251_in_dense_22269, _new_rank_new_22253, _new_rank_merged_22254, _G_T_22275, _G_stored_22277, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_nnz_22272, __active_22251_use_dense_22270, __active_22251_to_sparse_22271, __active_22251_stored_22273, __active_result_22256_nnz_22264, __active_result_22256_use_dense_22262, __active_result_22256_to_sparse_22263, __active_result_22256_stored_22265, _push_pull_cost_22278, _push_pull_cost_22279, _push_pull_condition_22280, _short_circuit_23949, ___active_result_22256_alt_22259_stored_22282, _push_pull_cost_22285, _push_pull_cost_22286, _push_pull_condition_22287, _short_circuit_24202, __active_result_22256_in_alt_22266, __active_22251_in_alt_22274
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_22243 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_22243, G, damping, max_iter, tolerance, ) = kernel_09d58e6e637549bca37f0d71f77eca91(G, damping, max_iter, tolerance, _init_arg_22243)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_22243[]))), Int(_init_arg_22243[])))
    _init_arg_22243 = glam_release!(_init_arg_22243, glam_args)
    degree = glam_outdegree(G)
    _degree_22240 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_22241 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_22249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_22249, _degree_22240, _rank_22241, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_3939db2c987f46c697e331aacb458656(degree, damping, G, rank, max_iter, tolerance, _degree_22240, teleport, _rank_22241, rank_diff, iter, _condition_22249, finch_size(degree, 0), finch_size(rank, 0), finch_size(_degree_22240, 0), finch_size(_rank_22241, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_22249[]
        _condition_22249 = glam_release!(_condition_22249, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22241, 0), ))
        _weight_prev_22250 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22241, 0), ))
        _init_arg_22258 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_22240, _init_arg_22258, _rank_22241, _weight_prev_22250, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_3fca7955a2ff4624b2a221a8d624a59a(_rank_22241, _degree_22240, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_22250, _init_arg_22258, finch_size(_rank_22241, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_22251 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22258[]))), Int(_init_arg_22258[])))
        _init_arg_22258 = glam_release!(_init_arg_22258, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_22242 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_22249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_22257 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_22251, _condition_22249, _degree_22240, _init_arg_22257, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5c55e499497c4cc88fe7d4e4a9255624(G, weight, teleport, _rank_22241, iter, max_iter, tolerance, _active_22251, _degree_22240, _weight_prev_22250, degree, new_rank, _new_rank_22242, rank_diff, rank, _condition_22249, _init_arg_22257, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_22241, 0), finch_size(new_rank, 0), finch_size(_new_rank_22242, 0))
        _rank_22241 = glam_release!(_rank_22241, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_22256 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22257[]))), Int(_init_arg_22257[])))
        _init_arg_22257 = glam_release!(_init_arg_22257, glam_args)
        _G_nonfill_22255 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _init_arg_22260 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_G_nonfill_22255, _active_22251, _condition_22249, _degree_22240, _init_arg_22260, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_853df0d1b6c64e908b0c2ee353a46681(G, _active_result_22256, _active_22251, _condition_22249, _degree_22240, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_22255, _init_arg_22260, finch_size(G, 0), finch_size(G, 1))
        _active_result_22256 = glam_release!(_active_result_22256, glam_args)
        __active_result_22256_alt_22259 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22260[]))), Int(_init_arg_22260[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22260[])), Finch.PlusOneVector(Int64[])))
        _init_arg_22260 = glam_release!(_init_arg_22260, glam_args)
        __active_result_22256_in_dense_22261 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_22268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _condition_22249, _degree_22240, _init_arg_22268, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_89fd5b7127b54a97ad6840c24aecfdb8(_active_22251, __active_result_22256_alt_22259, _G_nonfill_22255, _condition_22249, _degree_22240, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_22256_in_dense_22261, _init_arg_22268)
        _active_22251 = glam_release!(_active_22251, glam_args)
        __active_22251_alt_22267 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22268[]))), Int(_init_arg_22268[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22268[])), Finch.PlusOneVector(Int64[])))
        _init_arg_22268 = glam_release!(_init_arg_22268, glam_args)
        __active_22251_in_dense_22269 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _condition_22249, _degree_22240, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_e306d4f16e204ee98848de11d1b2f288(__active_22251_alt_22267, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _condition_22249, _degree_22240, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, __active_22251_in_dense_22269)
        while _condition_22249[]
            _condition_22249 = glam_release!(_condition_22249, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22242, 0), ))
            _active_22251 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_22242, 0), ))
            _active_result_22256 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_22242, 0), ))
            _new_rank_new_22253 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22242, 0), ))
            _new_rank_merged_22254 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22242, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_22249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_22252, glam_args)
            (__active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _active_22251, _active_result_22256, _condition_22249, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_0bfb62c0118c4c469469b0b2778bcb50(_new_rank_22242, _degree_22240, _weight_prev_22250, _G_nonfill_22255, G, _new_rank_last_22252, teleport, rank, iter, max_iter, tolerance, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, degree, weight, _active_22251, _active_result_22256, _new_rank_new_22253, _new_rank_merged_22254, rank_diff, _condition_22249, finch_size(_new_rank_22242, 0), finch_size(_weight_prev_22250, 0), finch_size(_G_nonfill_22255, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_22251, 0), finch_size(_active_result_22256, 0), finch_size(_new_rank_merged_22254, 0))
            _degree_22240 = glam_release!(_degree_22240, glam_args)
            _new_rank_new_22253 = glam_release!(_new_rank_new_22253, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            _G_T_22275 = glam_transpose(G, (1, 0,))
            _G_stored_22277 = glam_dimension_size(G, 1)
            __G_T_22275_stored_22276 = glam_dimension_size(_G_T_22275, 1)
            __G_T_22281_stored_22283 = glam_dimension_size(_G_T_22275, 1)
            while _condition_22249[]
                _condition_22249 = glam_release!(_condition_22249, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22242, 0), ))
                (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1b90d6f9e3aa4972850747a5a4cb333e(_new_rank_22242, degree, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_22242, 0))
                _new_rank_22242 = glam_release!(_new_rank_22242, glam_args)
                if __active_22251_in_dense_22269[]
                    __active_22251_in_dense_22269 = glam_release!(__active_22251_in_dense_22269, glam_args)
                    _active_22251 = glam_release!(_active_22251, glam_args)
                    _active_22251 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_22250, 0), ))
                    __active_22251_nnz_22272 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_22251_use_dense_22270 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_22251_to_sparse_22271 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_to_sparse_22271, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_aa96ba61cf8443989c9768de99e72424(_weight_prev_22250, weight, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_result_22256, _new_rank_last_22252, G, degree, iter, max_iter, rank, teleport, tolerance, _active_22251, __active_22251_nnz_22272, __active_22251_use_dense_22270, __active_22251_to_sparse_22271, finch_size(_weight_prev_22250, 0), finch_size(_active_22251, 0))
                    __active_22251_nnz_22272 = glam_release!(__active_22251_nnz_22272, glam_args)
                    if __active_22251_to_sparse_22271[]
                        __active_22251_to_sparse_22271 = glam_release!(__active_22251_to_sparse_22271, glam_args)
                        __active_22251_alt_22267 = glam_release!(__active_22251_alt_22267, glam_args)
                        __active_22251_alt_22267 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22251, 0), ))
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_87843649a07440f1810397c55556451c(_active_22251, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_22251_alt_22267, finch_size(_active_22251, 0))
                    else
                        __active_22251_to_sparse_22271 = glam_release!(__active_22251_to_sparse_22271, glam_args)
                    end
                else
                    __active_22251_in_dense_22269 = glam_release!(__active_22251_in_dense_22269, glam_args)
                    __active_22251_alt_22267 = glam_release!(__active_22251_alt_22267, glam_args)
                    __active_22251_alt_22267 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_weight_prev_22250, 0), ))
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b521b51b7204446f8e2fc97d93eb4902(_weight_prev_22250, weight, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, G, degree, iter, max_iter, rank, teleport, tolerance, __active_22251_alt_22267, finch_size(_weight_prev_22250, 0))
                    __active_22251_stored_22273 = glam_dimension_size(__active_22251_alt_22267, 0)
                    __active_22251_use_dense_22270 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_adfbc0086a1d4c3d930ea314a9453177(__active_22251_stored_22273, __active_22251_alt_22267, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_22251_use_dense_22270)
                    __active_22251_stored_22273 = glam_release!(__active_22251_stored_22273, glam_args)
                    if __active_22251_use_dense_22270[]
                        _active_22251 = glam_release!(_active_22251, glam_args)
                        _active_22251 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22251_alt_22267, 0), ))
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f15ef3269b9944539efadbd8b5f9600a(__active_22251_alt_22267, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_22251, finch_size(__active_22251_alt_22267, 0))
                    end
                end
                __active_22251_in_dense_22269 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_22251_use_dense_22270, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1e58fb59a3164f8e9ac6c3907fc27a89(__active_22251_use_dense_22270, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_22251_in_dense_22269)
                if __active_22251_use_dense_22270[]
                    __active_22251_use_dense_22270 = glam_release!(__active_22251_use_dense_22270, glam_args)
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_6db57cd240d848acbeab5e829e97c8dc(_active_22251, weight, _weight_prev_22250, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_result_22256, _new_rank_last_22252, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_22251, 0))
                    if __active_result_22256_in_dense_22261[]
                        __active_result_22256_in_dense_22261 = glam_release!(__active_result_22256_in_dense_22261, glam_args)
                        _active_result_22256 = glam_release!(_active_result_22256, glam_args)
                        _active_result_22256 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_22255, 1), ))
                        __active_result_22256_nnz_22264 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_22256_use_dense_22262 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_22256_to_sparse_22263 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_to_sparse_22263, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5e571168e29f43c69bb2831e3fdb4fd7(_active_22251, _G_nonfill_22255, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, _G_T_22275, _G_stored_22277, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22256, __active_result_22256_nnz_22264, __active_result_22256_use_dense_22262, __active_result_22256_to_sparse_22263, finch_size(_active_22251, 0), finch_size(_G_nonfill_22255, 1), finch_size(_active_result_22256, 0))
                        __active_result_22256_nnz_22264 = glam_release!(__active_result_22256_nnz_22264, glam_args)
                        if __active_result_22256_to_sparse_22263[]
                            __active_result_22256_to_sparse_22263 = glam_release!(__active_result_22256_to_sparse_22263, glam_args)
                            __active_result_22256_alt_22259 = glam_release!(__active_result_22256_alt_22259, glam_args)
                            __active_result_22256_alt_22259 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_22256, 0), ))
                            (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7515f9d23e4b4c658373131241eb3b52(_active_result_22256, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_alt_22259, finch_size(_active_result_22256, 0))
                        else
                            __active_result_22256_to_sparse_22263 = glam_release!(__active_result_22256_to_sparse_22263, glam_args)
                        end
                    else
                        __active_result_22256_in_dense_22261 = glam_release!(__active_result_22256_in_dense_22261, glam_args)
                        __active_result_22256_alt_22259 = glam_release!(__active_result_22256_alt_22259, glam_args)
                        __active_result_22256_alt_22259 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_22255, 1), ))
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_96e1c0e10f3642a98fefabd714591e57(_active_22251, _G_nonfill_22255, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, _G_T_22275, _G_stored_22277, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_alt_22259, finch_size(_active_22251, 0), finch_size(_G_nonfill_22255, 1))
                        __active_result_22256_stored_22265 = glam_dimension_size(__active_result_22256_alt_22259, 0)
                        __active_result_22256_use_dense_22262 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5727b8acaad54dada422d2b7e7a81746(__active_result_22256_stored_22265, __active_result_22256_alt_22259, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_use_dense_22262)
                        __active_result_22256_stored_22265 = glam_release!(__active_result_22256_stored_22265, glam_args)
                        if __active_result_22256_use_dense_22262[]
                            _active_result_22256 = glam_release!(_active_result_22256, glam_args)
                            _active_result_22256 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_22256_alt_22259, 0), ))
                            (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3be64ab56bc5463f86d7a542ea66601e(__active_result_22256_alt_22259, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22256, finch_size(__active_result_22256_alt_22259, 0))
                        end
                    end
                else
                    __active_22251_use_dense_22270 = glam_release!(__active_22251_use_dense_22270, glam_args)
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b5f096f98a5048c0a38518dc65c037a2(__active_22251_alt_22267, weight, _weight_prev_22250, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_22251_alt_22267, 0))
                    if __active_result_22256_in_dense_22261[]
                        __active_result_22256_in_dense_22261 = glam_release!(__active_result_22256_in_dense_22261, glam_args)
                        _active_result_22256 = glam_release!(_active_result_22256, glam_args)
                        _active_result_22256 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_22255, 1), ))
                        __active_result_22256_nnz_22264 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_22256_use_dense_22262 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_22256_to_sparse_22263 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_to_sparse_22263, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_349629ab48b1458ca9db5cfbae71131e(__active_22251_alt_22267, _G_nonfill_22255, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_in_dense_22269, __active_result_22256_alt_22259, _G_T_22275, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22256, __active_result_22256_nnz_22264, __active_result_22256_use_dense_22262, __active_result_22256_to_sparse_22263, finch_size(__active_22251_alt_22267, 0), finch_size(_G_nonfill_22255, 1), finch_size(_active_result_22256, 0))
                        __active_result_22256_nnz_22264 = glam_release!(__active_result_22256_nnz_22264, glam_args)
                        if __active_result_22256_to_sparse_22263[]
                            __active_result_22256_to_sparse_22263 = glam_release!(__active_result_22256_to_sparse_22263, glam_args)
                            __active_result_22256_alt_22259 = glam_release!(__active_result_22256_alt_22259, glam_args)
                            __active_result_22256_alt_22259 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_22256, 0), ))
                            (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7515f9d23e4b4c658373131241eb3b52(_active_result_22256, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_alt_22259, finch_size(_active_result_22256, 0))
                        else
                            __active_result_22256_to_sparse_22263 = glam_release!(__active_result_22256_to_sparse_22263, glam_args)
                        end
                    else
                        __active_result_22256_in_dense_22261 = glam_release!(__active_result_22256_in_dense_22261, glam_args)
                        __active_result_22256_alt_22259 = glam_release!(__active_result_22256_alt_22259, glam_args)
                        __active_result_22256_alt_22259 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_22255, 1), ))
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_860db14e34fe44d88056eeb6ce621397(__active_22251_alt_22267, _G_nonfill_22255, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_in_dense_22269, _G_T_22275, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_alt_22259, finch_size(__active_22251_alt_22267, 0), finch_size(_G_nonfill_22255, 1))
                        __active_result_22256_stored_22265 = glam_dimension_size(__active_result_22256_alt_22259, 0)
                        __active_result_22256_use_dense_22262 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5727b8acaad54dada422d2b7e7a81746(__active_result_22256_stored_22265, __active_result_22256_alt_22259, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_use_dense_22262)
                        __active_result_22256_stored_22265 = glam_release!(__active_result_22256_stored_22265, glam_args)
                        if __active_result_22256_use_dense_22262[]
                            _active_result_22256 = glam_release!(_active_result_22256, glam_args)
                            _active_result_22256 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_22256_alt_22259, 0), ))
                            (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3be64ab56bc5463f86d7a542ea66601e(__active_result_22256_alt_22259, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_22256, finch_size(__active_result_22256_alt_22259, 0))
                        end
                    end
                end
                __active_result_22256_in_dense_22261 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, __active_result_22256_use_dense_22262, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1fea46503a5d4a86984ab0205ca5f284(__active_result_22256_use_dense_22262, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_22256_in_dense_22261)
                if __active_result_22256_use_dense_22262[]
                    __active_result_22256_use_dense_22262 = glam_release!(__active_result_22256_use_dense_22262, glam_args)
                    _push_pull_cost_22278 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_22279 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_22280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _push_pull_condition_22280, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_19fedcc6cdf34dd6a13c69cb9c8e24ca(_active_result_22256, _G_T_22275, __G_T_22275_stored_22276, weight, G, _G_stored_22277, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _active_22251, _new_rank_last_22252, _weight_prev_22250, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_22278, _push_pull_cost_22279, _push_pull_condition_22280)
                    _push_pull_cost_22278 = glam_release!(_push_pull_cost_22278, glam_args)
                    _push_pull_cost_22279 = glam_release!(_push_pull_cost_22279, glam_args)
                    if _push_pull_condition_22280[]
                        _push_pull_condition_22280 = glam_release!(_push_pull_condition_22280, glam_args)
                        _new_rank_new_22253 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22256, 0), ))
                        _short_circuit_23949 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _new_rank_new_22253, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_dc1da0625f5441249a867f0dd8feb4f1(_active_result_22256, _G_T_22275, weight, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22253, _short_circuit_23949, finch_size(_active_result_22256, 0), finch_size(_G_T_22275, 1))
                        _short_circuit_23949 = glam_release!(_short_circuit_23949, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_22280 = glam_release!(_push_pull_condition_22280, glam_args)
                        _new_rank_new_22253 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22256, 0), ))
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _new_rank_new_22253, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_ce997544c430402586100864a4e73039(_active_result_22256, G, weight, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _new_rank_last_22252, _weight_prev_22250, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22253, finch_size(_active_result_22256, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_22254 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22256, 0), ))
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_merged_22254, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_eedad7f2ae0048a5a46a6f002e17049f(_active_result_22256, _new_rank_new_22253, _new_rank_last_22252, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_22254, finch_size(_active_result_22256, 0))
                    _new_rank_last_22252 = glam_release!(_new_rank_last_22252, glam_args)
                    _new_rank_new_22253 = glam_release!(_new_rank_new_22253, glam_args)
                else
                    __active_result_22256_use_dense_22262 = glam_release!(__active_result_22256_use_dense_22262, glam_args)
                    ___active_result_22256_alt_22259_stored_22282 = glam_dimension_size(__active_result_22256_alt_22259, 0)
                    _push_pull_cost_22285 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_22286 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_22287 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _push_pull_condition_22287, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ee88b92b56a04939ac532533eb79ced0(___active_result_22256_alt_22259_stored_22282, _G_T_22275, __G_T_22281_stored_22283, weight, G, _G_stored_22277, __G_T_22275_stored_22276, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_nonfill_22255, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_22285, _push_pull_cost_22286, _push_pull_condition_22287)
                    ___active_result_22256_alt_22259_stored_22282 = glam_release!(___active_result_22256_alt_22259_stored_22282, glam_args)
                    _push_pull_cost_22285 = glam_release!(_push_pull_cost_22285, glam_args)
                    _push_pull_cost_22286 = glam_release!(_push_pull_cost_22286, glam_args)
                    if _push_pull_condition_22287[]
                        _push_pull_condition_22287 = glam_release!(_push_pull_condition_22287, glam_args)
                        _new_rank_new_22253 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_22256_alt_22259, 0), ))
                        _short_circuit_24202 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _new_rank_new_22253, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_0a6798a7eb9a491db96daa58b9b88e68(__active_result_22256_alt_22259, _G_T_22275, weight, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_in_dense_22261, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22253, _short_circuit_24202, finch_size(__active_result_22256_alt_22259, 0), finch_size(_G_T_22275, 1))
                        _short_circuit_24202 = glam_release!(_short_circuit_24202, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_22287 = glam_release!(_push_pull_condition_22287, glam_args)
                        _new_rank_new_22253 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_22256_alt_22259, 0), ))
                        (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _new_rank_new_22253, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_2fdea99f7aeb44dbad2bb4ddceaa5cec(__active_result_22256_alt_22259, G, weight, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_last_22252, _weight_prev_22250, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22253, finch_size(__active_result_22256_alt_22259, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_22254 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_22256_alt_22259, 0), ))
                    (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _new_rank_merged_22254, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_dd9ca1ef8341436598367a6e9a94104f(__active_result_22256_alt_22259, _new_rank_new_22253, _new_rank_last_22252, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_22254, finch_size(__active_result_22256_alt_22259, 0))
                    _new_rank_last_22252 = glam_release!(_new_rank_last_22252, glam_args)
                    _new_rank_new_22253 = glam_release!(_new_rank_new_22253, glam_args)
                end
                _new_rank_last_22252 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_22254, 0), ))
                _new_rank_22242 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_22254, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_22249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _condition_22249, _new_rank_22242, _new_rank_last_22252, _weight_prev_22250, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_150353568bfd47249fd2851bb9d6a480(_new_rank_merged_22254, teleport, rank, iter, max_iter, tolerance, __G_T_22275_stored_22276, __G_T_22281_stored_22283, __active_22251_alt_22267, __active_22251_in_dense_22269, __active_result_22256_alt_22259, __active_result_22256_in_dense_22261, _G_T_22275, _G_nonfill_22255, _G_stored_22277, _active_22251, _active_result_22256, _weight_prev_22250, G, degree, _new_rank_last_22252, _new_rank_22242, rank_diff, _condition_22249, finch_size(_new_rank_merged_22254, 0), finch_size(rank, 0), finch_size(_new_rank_22242, 0))
                _new_rank_merged_22254 = glam_release!(_new_rank_merged_22254, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_22249 = glam_release!(_condition_22249, glam_args)
            break
        end
        _condition_22249 = glam_release!(_condition_22249, glam_args)
        __active_result_22256_in_alt_22266 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_22251_in_dense_22269, __active_result_22256_in_alt_22266, rank, ) = kernel_dce4cef3cc8e4ba49d4f311869a0c084(__active_result_22256_in_dense_22261, __active_22251_in_dense_22269, rank, __active_result_22256_in_alt_22266)
        __active_22251_alt_22267 = glam_release!(__active_22251_alt_22267, glam_args)
        __active_result_22256_alt_22259 = glam_release!(__active_result_22256_alt_22259, glam_args)
        __active_result_22256_in_dense_22261 = glam_release!(__active_result_22256_in_dense_22261, glam_args)
        _G_nonfill_22255 = glam_release!(_G_nonfill_22255, glam_args)
        _active_22251 = glam_release!(_active_22251, glam_args)
        _active_result_22256 = glam_release!(_active_result_22256, glam_args)
        _degree_22240 = glam_release!(_degree_22240, glam_args)
        _new_rank_22242 = glam_release!(_new_rank_22242, glam_args)
        _new_rank_last_22252 = glam_release!(_new_rank_last_22252, glam_args)
        _weight_prev_22250 = glam_release!(_weight_prev_22250, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_22256_in_alt_22266[]
            __active_result_22256_in_alt_22266 = glam_release!(__active_result_22256_in_alt_22266, glam_args)
        else
            __active_result_22256_in_alt_22266 = glam_release!(__active_result_22256_in_alt_22266, glam_args)
        end
        __active_22251_in_alt_22274 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_22251_in_alt_22274, rank, ) = kernel_79d38f5f1a6b4ef9919958e625571afa(__active_22251_in_dense_22269, rank, __active_22251_in_alt_22274)
        __active_22251_in_dense_22269 = glam_release!(__active_22251_in_dense_22269, glam_args)
        if __active_22251_in_alt_22274[]
            __active_22251_in_alt_22274 = glam_release!(__active_22251_in_alt_22274, glam_args)
        else
            __active_22251_in_alt_22274 = glam_release!(__active_22251_in_alt_22274, glam_args)
        end
        break
    end
    _condition_22249 = glam_release!(_condition_22249, glam_args)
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
