# GLAM manual push-pull BFS, run entirely in Julia.
#
# The kernels below are the Finch kernels GLAM compiled for BFS_MANUAL_PUSH_PULL
# in glam_kernel.py, copied from kernels/manual_push_pull/. bfs_driver at the
# bottom replays the GLAM Assembly program the interpreter evaluates, so timing
# it leaves out the Python interpreter and runtime overhead.
#
# Regenerate the kernels with `glam_kernel.py --dump-kernels` if the compiler
# changes; their names change on every compile.

using Finch

# compiled program 0, block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level :: BufferizedNDArray, n :: Scalar(val: finch.int_), visited :: BufferizedNDArray, fnz_count :: BufferizedNDArray, level_idx :: BufferizedNDArray, #condition#294 :: BufferizedNDArray
# produces: #condition#294, G, G_T, fnz_count, frontier, level, level_idx, n, visited

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(1, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(1, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
    Finch.@finch_kernel function kernel_9bb85fbe0b194eaa8015979b789e489e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= 1
        v7[] <<Finch.initwrite(1)>>= 1
        v6 .= 1
        v6[] <<Finch.initwrite(1)>>= 1
        v8 .= true
        v8[] <<Finch.initwrite(true)>>= (v6[] > 0)
        return v8,v0,v1,v6,v2,v3,v7,v4,v5
    end
end)

# compiled program 0, block kernel 1
# arguments: level :: BufferizedNDArray, frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: BufferizedNDArray, visited :: BufferizedNDArray, fnz_count :: BufferizedNDArray, n :: Scalar(val: finch.int_), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#295 :: BufferizedNDArray
# produces: #condition#295, G, G_T, frontier, level, level_idx, n, visited

eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(1, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
    Finch.@finch_kernel function kernel_25cb55034bff4defa5e2d4bd4ea7ce24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        for v16 = 1:v10
            v0[v16] |= (v1[v16] * v2[])
        end
        for v17 = 1:v10
            v3[v17] |= v1[v17]
        end
        v8 .= false
        v8[] := ((v4[] / v5[]) > 0.01)
        return v8,v6,v7,v1,v0,v2,v5,v3
    end
end)

# compiled program 0, block kernel 2
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: BufferizedNDArray, G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: BufferizedNDArray, level_idx :: BufferizedNDArray, n :: Scalar(val: finch.int_), #frontier#296 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#350 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: G, G_T, frontier, level, level_idx, n, visited

eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(1, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.ShortCircuitScalar{false, Bool}()
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_2f9af6776ef440d5986bc5ca5140460c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= false
        for v17 = 1:v10
            if (v2[v17] == false)
                v8 .= false
                for v18 = 1:v9
                    v8[] |= Finch.and(Finch.and(v0[Finch.follow(v18)],v1[v18,v17]),!(v2[v17]))
                end
                v7[v17] |= v8[]
            end
        end
        return v3,v1,v7,v4,v5,v6,v2
    end
end)

# compiled program 0, block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: BufferizedNDArray, G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: BufferizedNDArray, level_idx :: BufferizedNDArray, n :: Scalar(val: finch.int_), #frontier#297 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: G, G_T, frontier, level, level_idx, n, visited

eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(1, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_1b93052191a3462f877987b2b4410007(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v7 .= false
        for v16 = 1:v8
            if (v0[v16] != false)
                for v17 = 1:v10
                    v7[v17] |= Finch.and(Finch.and(v0[v16],v1[v17,v16]),!(v2[v17]))
                end
            end
        end
        return v1,v3,v7,v4,v5,v6,v2
    end
end)

# compiled program 0, block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: BufferizedNDArray, G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G_T :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: BufferizedNDArray, n :: Scalar(val: finch.int_), visited :: BufferizedNDArray, fnz_count :: BufferizedNDArray, #condition#294 :: BufferizedNDArray, #short_circuit#407 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #condition#294, G, G_T, fnz_count, frontier, level, level_idx, n, visited

eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(1, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.ShortCircuitScalar{0, Int64}()
        v10 = 1
    Finch.@finch_kernel function kernel_388874f720294e77be3808359546ea13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= 0
        v9 .= 0
        for v17 = 1:v10
            v9[] += (v0[v17] * 1)
        end
        v7[] += v9[]
        v1[] += 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v8,v2,v3,v7,v0,v4,v1,v5,v6
    end
end)

# Kernel roles, by the block of the GLAM program they compile.
const bfs_init = kernel_9bb85fbe0b194eaa8015979b789e489e      # block 0: loop setup
const bfs_head = kernel_25cb55034bff4defa5e2d4bd4ea7ce24      # block 1: level, visited, branch condition
const bfs_pull = kernel_2f9af6776ef440d5986bc5ca5140460c      # block 2: pull step
const bfs_push = kernel_1b93052191a3462f877987b2b4410007      # block 3: push step
const bfs_tail = kernel_388874f720294e77be3808359546ea13      # block 4: frontier count, loop condition

"""The 0-d tensor t with fill f, sharing t's storage."""
refill(t, f) = Tensor(ElementLevel(f, t.lvl.val))

"""
    bfs_driver(G, G_T, frontier, n)

Replay the GLAM Assembly program of BFS_MANUAL_PUSH_PULL:

    visited = _full(n, False)
    level = _full(n, 0)
    #condition#0, ... = init(...)
    while #condition#0
        #condition#1, ... = head(...)
        if #condition#1
            frontier = pull(...)
        else
            frontier = push(...)
        end
        #condition#0, ... = tail(...)
    end
    return level

frontier must hold the source and is overwritten, so pass a fresh one per run.
"""
function bfs_driver(G, G_T, frontier, n::Int)
    # Eager statements.
    visited = Tensor(DenseLevel(ElementLevel(false, zeros(Bool, n)), n))
    level = Tensor(DenseLevel(ElementLevel(0, zeros(Int64, n)), n))

    # Scalars, with the fills the kernels were compiled for.
    n_s = Tensor(ElementLevel(0, Int64[n]))
    fnz_count = Tensor(ElementLevel(1, Int64[0]))
    level_idx = Tensor(ElementLevel(1, Int64[0]))
    cond_loop = Tensor(ElementLevel(true, Bool[false]))
    cond_pull = Tensor(ElementLevel(false, Bool[false]))
    sc_pull = ShortCircuitScalar{false, Bool}()
    sc_tail = ShortCircuitScalar{0, Int64}()

    # The branch kernels write the next frontier into a temporary and return
    # it in place of frontier, so the two buffers swap every iteration.
    next_frontier = deepcopy(frontier)

    bfs_init(G, G_T, frontier, level, n_s, visited, fnz_count, level_idx, cond_loop)
    # Fills are part of a tensor's type, and the later kernels were compiled
    # for different fills of these two than bfs_init.
    fnz_count = refill(fnz_count, 0)
    cond_loop = refill(cond_loop, false)
    while cond_loop[]
        bfs_head(level, frontier, level_idx, visited, fnz_count, n_s, G, G_T,
            cond_pull, n)
        if cond_pull[]
            bfs_pull(frontier, G_T, visited, G, level, level_idx, n_s,
                next_frontier, sc_pull, n, n)
        else
            bfs_push(frontier, G, visited, G_T, level, level_idx, n_s,
                next_frontier, n, n)
        end
        frontier, next_frontier = next_frontier, frontier
        bfs_tail(frontier, level_idx, G, G_T, level, n_s, visited, fnz_count,
            cond_loop, sc_tail, n)
    end
    return level
end
