module Glam_bellman_ford_standard

using Finch

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# Transposes the GLAM backend runs outside of Finch kernels.

using SparseArrays

# The transposes the caller provided for this call, each matrix keyed to its
# transpose and each transpose to its matrix. glam_call fills it around the
# driver.
const GLAM_TRANSPOSES = IdDict{Any, Any}()

# The transpose of A: the one the caller provided, or else a fresh one.
function glam_transpose(A)
    haskey(GLAM_TRANSPOSES, A) && return GLAM_TRANSPOSES[A]
    return glam_compute_transpose(A)
end

# Transpose a Dense(SparseList) matrix with SparseArrays: view it as a
# SparseMatrixCSC, transpose that, which SparseArrays does with halfperm!,
# and view the result as a Dense(SparseList) matrix again. The ptr and idx
# vectors are 0-based in a PlusOneVector, as the kernels take them, and
# 1-based in a SparseMatrixCSC, so they are shifted on the way in and out.
function glam_compute_transpose(A)
    sparse_lvl = A.lvl.lvl
    n = A.lvl.shape
    m = sparse_lvl.shape
    S = SparseMatrixCSC(
        m, n, sparse_lvl.ptr.data .+ 1, sparse_lvl.idx.data .+ 1, sparse_lvl.lvl.val
    )
    T = copy(transpose(S))
    lvl = Finch.ElementLevel(Finch.fill_value(A), T.nzval)
    lvl = Finch.SparseListLevel(
        lvl, n, Finch.PlusOneVector(T.colptr .- 1), Finch.PlusOneVector(T.rowval .- 1)
    )
    return Finch.Tensor(Finch.DenseLevel(lvl, m))
end

# Out-degrees the GLAM backend computes outside of Finch kernels.

# The out-degrees of the Dense(SparseList) matrix A, as a Dense vector of
# Int64 with fill 0: row i holds ptr[i+1] - ptr[i] entries, so this reads only
# the ptr vector instead of iterating over the matrix.
function glam_out_degree(A)
    ptr = A.lvl.lvl.ptr.data
    n = A.lvl.shape
    deg = Vector{Int64}(undef, n)
    @inbounds for i in 1:n
        deg[i] = ptr[i + 1] - ptr[i]
    end
    return Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, deg), n))
end

# Stored entry counts the GLAM backend computes outside of Finch kernels.

# The number of entries the innermost level of A stores, as an Int64 scalar
# with fill 0. A Dense level stores every position, and a sparse level the
# positions its ptr vector spans, so this reads no index or value vector.
function glam_stored(A)
    n = glam_stored_positions(A.lvl, 1)
    return Finch.Tensor(Finch.ElementLevel(0, Int64[n]))
end

glam_stored_positions(lvl::Finch.ElementLevel, n) = n

function glam_stored_positions(lvl::Finch.DenseLevel, n)
    return glam_stored_positions(lvl.lvl, n * lvl.shape)
end

function glam_stored_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
    n,
)
    return glam_stored_positions(lvl.lvl, lvl.ptr[n + 1] - lvl.ptr[1])
end

# Free pools of tensors for the GLAM drivers to reuse. A driver acquires the
# tensors its kernels overwrite from the pool of their type, and releases the
# tensors nothing reads again to it. Only the types a driver acquires have a
# pool, and each pool keeps at most GLAM_POOL_CAPACITY tensors, dropping the
# oldest first.
const GLAM_POOL_CAPACITY = 16
const GLAM_POOLS = IdDict{Type, Vector}()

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

# Release tns unless it is one of the arguments the driver was called with,
# or a transpose the caller provided.
function glam_release!(tns, args::Tuple)
    any(arg -> arg === tns, args) && return nothing
    haskey(GLAM_TRANSPOSES, tns) || glam_release!(tns)
    return nothing
end

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#168 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#168, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_2f932db57845495ca1d69a22929ff066(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#171, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_938415d5938441c8b83c5004bc3ea5fd(v0,v1,v2,v3,v4)
        v0[identity(v1[] + 1)] := 0.0
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= 0
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= (v3[] < (finch_size(v2,0) - 1))
        return v4,v0,v2,v3
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#173 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#174 :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#175 :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#177 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#173, #G_stored#174, #push_pull_condition#177, D, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
    Finch.@finch_kernel function kernel_2d28215b98b04e649e7294525dfb3a6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        for v15 = 1:v9
            v5[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (min(finch_size(v0,0),finch_size(v2,0)) * (v3[] / max(finch_size(v2,0),1)))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v6[] <= v7[])
        return v1,v3,v8,v0,v5,v2,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#173 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#174 :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#224 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #D#167, #G_T#173, #G_stored#174, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.ShortCircuitScalar{Inf, Float64}()
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_ae6cacdba7314f7ea8ee1f12db64f8a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        for v15 = 1:v9
            v7 .= Inf
            for v16 = 1:v8
                v7[] <<min>>= (v0[v16] + v1[v16,v15])
            end
            v6[v15] <<min>>= v7[]
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#173 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#174 :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D#167, #G_T#173, #G_stored#174, D_old, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_e33e35ce96c344e39d6894e1f17f9430(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        v6 .= Inf
        for v14 = 1:v7
            if (v0[v14] != Inf)
                for v15 = 1:v9
                    v6[v15] <<min>>= (v0[v14] + v1[v15,v14])
                end
            end
        end
        return v6,v2,v3,v4,v1,v5
    end
end)

# block kernel 5
# arguments: #D#167 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_old :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#173 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#174 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#173, #G_stored#174, #condition#172, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
    Finch.@finch_kernel function kernel_e323284861be46abb72f98e8474432f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        for v16 = 1:v9
            v6[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v1[] += 1
        v7 .= false
        for v17 = 1:v9
            v7[] |= (v0[v17] != v2[v17])
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v3,v4,v8,v6,v5,v1
    end
end)

# block kernel 6
# arguments: t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_T#173 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#174 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #condition#171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_T#173, #G_stored#174, #condition#171, D, G, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b18229df84d944a187da8a1d7ddee9e4(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= (v0[] < (finch_size(v1,0) - 1))
        return v2,v3,v5,v4,v1,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))

function bellman_ford_standard(G, source)
    local _init_arg_168, D, t, _condition_171, _G_T_173, _G_stored_174, D_old, _push_pull_cost_175, _push_pull_cost_176, _push_pull_condition_177, glam_results, _D_167, _short_circuit_224, changed, _condition_172
    glam_args = (G, source, )
    _init_arg_168 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_168, G, source, ) = kernel_2f932db57845495ca1d69a22929ff066(G, source, _init_arg_168)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_168[]))), Int(_init_arg_168[])))
    glam_release!(_init_arg_168)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_171 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_171, D, G, t, ) = kernel_938415d5938441c8b83c5004bc3ea5fd(D, source, G, t, _condition_171)
    _G_T_173 = glam_transpose(G)
    _G_stored_174 = glam_stored(G)
    while _condition_171[]
        glam_release!(_condition_171)
        D_old = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _push_pull_cost_175 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _push_pull_cost_176 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _push_pull_condition_177 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_results = kernel_2d28215b98b04e649e7294525dfb3a6e(D, _G_T_173, G, _G_stored_174, t, D_old, _push_pull_cost_175, _push_pull_cost_176, _push_pull_condition_177, finch_size(D, 0))
        glam_release!(_push_pull_cost_175)
        glam_release!(_push_pull_cost_176)
        (_G_T_173, _G_stored_174, _push_pull_condition_177, D, D_old, G, t, ) = glam_results
        if _push_pull_condition_177[]
            glam_release!(_push_pull_condition_177)
            _D_167 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_173, 0), ))
            _short_circuit_224 = Finch.ShortCircuitScalar{Inf, Float64}()
            glam_results = kernel_ae6cacdba7314f7ea8ee1f12db64f8a8(D, _G_T_173, _G_stored_174, D_old, G, t, _D_167, _short_circuit_224, finch_size(D, 0), finch_size(_G_T_173, 0))
            glam_release!(_short_circuit_224)
            glam_release!(D)
            (_D_167, _G_T_173, _G_stored_174, D_old, G, t, ) = glam_results
        else
            glam_release!(_push_pull_condition_177)
            _D_167 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
            glam_results = kernel_e33e35ce96c344e39d6894e1f17f9430(D, G, _G_T_173, _G_stored_174, D_old, t, _D_167, finch_size(D, 0), finch_size(G, 1))
            glam_release!(D)
            (_D_167, _G_T_173, _G_stored_174, D_old, G, t, ) = glam_results
        end
        D = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_167, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        glam_results = kernel_e323284861be46abb72f98e8474432f9(_D_167, t, D_old, _G_T_173, _G_stored_174, G, D, changed, _condition_172, finch_size(_D_167, 0))
        glam_release!(_D_167)
        glam_release!(D_old)
        glam_release!(changed)
        (_G_T_173, _G_stored_174, _condition_172, D, G, t, ) = glam_results
        if _condition_172[]
            glam_release!(_G_T_173, glam_args)
            glam_release!(_G_stored_174)
            glam_release!(_condition_172)
            glam_release!(t)
            break
        else
            glam_release!(_condition_172)
        end
        _condition_171 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_G_T_173, _G_stored_174, _condition_171, D, G, t, ) = kernel_b18229df84d944a187da8a1d7ddee9e4(t, G, _G_T_173, _G_stored_174, D, _condition_171)
    end
    glam_release!(_G_T_173, glam_args)
    glam_release!(_G_stored_174)
    glam_release!(_condition_171)
    glam_release!(t)
    return (D, )
end

function glam_call(matrices, transposes, args...)
    empty!(GLAM_TRANSPOSES)
    for (A, A_T) in zip(matrices, transposes)
        GLAM_TRANSPOSES[A] = A_T
        GLAM_TRANSPOSES[A_T] = A
    end
    results = bellman_ford_standard(args...)
    empty!(GLAM_TRANSPOSES)
    return results
end

end
