# GLAM

GLAM is domain-specific language for representing graph algorithms using control flow over einsums. A number of graph algorithms can be represented in a concise format through this language. Additionally, GLAM is an optimizing compiler that applies several loop-level optimizations to improve the performance of compiled code. The GLAM IR is compiled down to sparse kernels that are invoked through an execution layer. 

## Language

A GLAM program is a function followed by the format of each of its variables.
The function says what is computed (mechanism), built from `while` loops, `if`/`else`
branches, `break`, `continue`, `return`, tensor initializations, index assignments, and
einsum statements. The declarations after it say how each tensor is stored,
so the same function can run with other formats by changing only them.

```
function bellman_ford(G, source, max_iter)
    D = Tensor(size(G, 0))
    D[source[]] = 0.0
    t[] = 0
    while t[] < max_iter[]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
max_iter: Scalar(0)
D: Tensor(Dense(Element(Inf)))
t: Scalar(0)
```

### Formats

GLAM supports scalars, 1D and 2D tensors. Every argument, every tensor the function creates, and every scalar it defines has one format.
`Tensor(...)` nests Finch.jl levels (`Dense`, `SparseList`, `SparseByteMap`) around an `Element` level holding the fill. The arguments a function is called with must
have their declared formats.

A scalar's format is `Scalar(fill)`, such as `t: Scalar(0)`, whose fill
gives its element type. `Tensor(Element(fill))` is rejected.

### Creating scalars

Scalars are created as follows

```
s[] += A[i]      # a reduction, starting from the identity of +
t[] = 0          # an assignment
```

### Creating tensors

Tensors can be created within a GLAM kernel as shown below:

```
D = Tensor(n[])          # a vector of n fills
D = Tensor(size(G, 0))   # a vector of size(G, 0) fills
```

Tensors of `Dense`/`SparseByteMap` format support index assignment.

```
D[0] = 0.0
D[source[]] = 0.0
D[n[] - 1] = v[] * 2.0
```

### Calls

Expressions may call two kinds of functions.

1. **Operators** (`equal`, `where`, `min`) apply to values. Every argument is
   an expression, so tensors are passed indexed, such as
   `where(active_D[i], D[i], Inf)` or `min(s[], 0)`.
2. **Attribute getters** read an attribute of a tensor, which is passed
   unindexed as their first argument. `size(T, k)` is the extent of axis `k`
   of `T`, where `k` is an integer literal. It lowers to Finch's `dimension`.

   ```
   n[] = size(G, 0)
   D = Tensor(size(G, 0) + 1)
   ```

### Einsum statements

Each einsum statement is one of three kinds, decided by its assignment
operator and by how the indices on the left-hand side (`lhs_idxs`) compare to
the indices that appear on the right-hand side (`rhs_idxs`).

| Kind | Form | Indices |
| --- | --- | --- |
| Elementwise | `A[lhs_idxs] = expr` | `set(lhs_idxs) == set(rhs_idxs)` |
| Reduction | `A[lhs_idxs] op= expr` | `set(lhs_idxs) < set(rhs_idxs)` |
| In-place | `A[lhs_idxs] op= expr` | `set(lhs_idxs) == set(rhs_idxs)` |

1. **Elementwise** statements evaluate `expr` at every point of `lhs_idxs`
   and overwrite `A` with the results.

   ```
   active_D[i] = D[i] != D_old[i]
   ```

2. **Reduction** statements reduce `expr` with `op` over the indices that
   appear only on the right-hand side. The reduction starts from the identity
   of `op`, whatever the fill of `A`, so `A` is overwritten and its previous
   value is not read.

   ```
   # reduces over i
   D_mask[j] min= where(active_D[i], D[i], Inf) + G[i, j]
   ```

3. **In-place** statements use the same `op=` syntax as reductions but reduce
   over no indices. They fold `expr` into the current value of `A`:

   ```
   A[lhs_idxs] op= expr
   ```

   is equivalent to

   ```
   A[lhs_idxs] = op(A[lhs_idxs], expr)
   ```

### Normalized GLAM programs

Normalized GLAM programs satisfy the following properties
1. Conditions of loops and branches are scalar aliases.
2. There is no overlap between alias listed in the lhs and rhs of a GLAM statement.

The `NORMALIZATION_PIPELINE` is responsible for normalizing the GLAM program.
Every tensor it introduces is created, and the format of every tensor and
scalar it introduces is added to the function's formats.


## Benchmarks

### Bellman-Ford

`benchmarking/bellman_ford/glam_kernel.py` runs single-source Bellman-Ford on
SuiteSparse HB/bcsstk15 (3948 nodes, 117816 non-zeros) from source 0 for the
39 iterations it takes to converge. Times are the minimum over 5 runs after
warmup (SciPy is a single run), and every variant matches SciPy's result.
`benchmarking/bellman_ford/handwritten_kernel.jl` holds standard and
active-set Bellman-Ford written directly in Finch, run on the same graph.

| Variant | Time |
|---|---|
| SciPy sparse BF | 367.55 ms |
| Standard GLAM | 2.79 ms |
| Standard GLAM + active set pass | 5.70 ms |
| Active set pass output, written by hand | 5.06 ms |
| Manual active-set GLAM | 1.96 ms |
| Handwritten standard Bellman-Ford (Finch) | 1.99 ms |
| Handwritten active-set Bellman-Ford (Finch) | 1.34 ms |

Run with `poetry run python benchmarking/bellman_ford/glam_kernel.py` and
`julia benchmarking/bellman_ford/handwritten_kernel.jl`.

### BFS

`benchmarking/bfs/glam_kernel.py` runs a level-synchronous BFS on SuiteSparse
SNAP/soc-Epinions1, made undirected (75888 nodes, 811480 non-zeros), from
source 0. The search takes 9 iterations. Times are the minimum over 5 runs
after warmup (SciPy is a single run), and every version matches SciPy's result.
The auto push-pull variant is the push-only program compiled with
`optimize=True`, so `InsertPushPullTraversal` rewrites it. The manual push-pull
variant (`BFS_MANUAL_PUSH_PULL`) is the program that pass produces, written by
hand and compiled without optimizations. Both pull, visiting (j, i) over a
transpose of G, when fewer nodes are unvisited than in the frontier, or when
the frontier is denser than 0.1, since pull visits the reduced index i
innermost. Otherwise they push. Both transpose G once per call. The variant
given G_T as an input (`BFS_MANUAL_PUSH_PULL_WITH_TRANSPOSE_INPUT`) is the
manual program with the transpose passed in instead.
`benchmarking/bfs/handwritten_kernel.jl` is the push-pull Finch BFS from
GlamBenchmarks, run on the same graph.

| Variant | Time |
|---|---|
| SciPy BFS | 9.65 ms |
| GLAM push-only BFS | 1.98 ms |
| GLAM auto push-pull BFS (`optimize=True`) | 4.46 ms |
| GLAM manual push-pull BFS | 3.85 ms |
| GLAM manual push-pull BFS, G_T as input | 1.76 ms |
| Handwritten push-pull BFS (Finch) | 0.97 ms |

Run with `poetry run python benchmarking/bfs/glam_kernel.py` and
`julia benchmarking/bfs/handwritten_kernel.jl`.
