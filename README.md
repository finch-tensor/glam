# GLAM

GLAM is domain-specific language for representing graph algorithms using control flow over einsums. A number of graph algorithms can be represented in a concise format through this language. Additionally, the GLAM compiler applies several loop-aware optimizations to improve the performance of compiled code. The GLAM IR is compiled down to sparse kernels that are invoked through an execution layer. 

## Language

A GLAM program is a function followed by the format of each of its variables.
The function says what is computed, built from `while` loops, `if`/`else`
branches, `break`, `continue`, `return`, creations, index assignments, and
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

G = Tensor(Dense(SparseList(Element(Inf))))
D = Tensor(Dense(Element(Inf)))
```

### Formats

Every tensor argument and every tensor the function creates has one format.
`Tensor(...)` nests Finch.jl levels (`Dense`, `SparseList`, `SparseByteMap`,
...) around an `Element` level holding the fill, which is a `true`/`false`,
integer, float, or `Inf` literal. The arguments a function is called with must
have their declared formats. A format declared for a tensor which is neither an
argument nor created raises a warning, and is ignored.

Scalars take no format. An argument without one is a scalar, and a scalar
variable is defined by its first write which doesn't read it, such as
`t[] = 0` or `s[] += A[i]`. Its type is that of the value written.

### Creating tensors

Tensors other than arguments are created before they are used:

```
D = Tensor(size(G, 0))   # a vector of size(G, 0) fills
```

`Tensor` takes one extent per level other than `Element`: a literal, a scalar
such as `n[]`, or an expression over them, which may read the sizes of tensors
such as `size(T, k) + 1`. Creating a tensor again resets it.

An index assignment stores a scalar value at a 0-based position. The position
and the value are literals, scalars, or expressions over them:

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

Passing an unindexed tensor to an operator, or anywhere but the first argument
of an attribute getter, is an error.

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
2. The extents of a creation are literals or scalars. Other expressions,
   including sizes, are assigned to scalars computed by a kernel.
3. A reduction writes a tensor whose fill is the identity of its op.
4. There is no overlap between alias listed in the lhs and rhs of a GLAM statement.

The `NORMALIZATION_PIPELINE` is responsible for normalizing the GLAM program.
Every tensor it introduces is created, and its format is added to the
function's formats.


## Benchmarks

### Bellman-Ford

`benchmarking/bellman_ford/glam_kernel.py` runs single-source Bellman-Ford on
SuiteSparse HB/bcsstk15 (3948 nodes, 117816 non-zeros) from source 0 for the
39 iterations it takes to converge. Times are over 5 runs after warmup, and
every variant matches SciPy's result.
`benchmarking/bellman_ford/handwritten_kernel.jl` holds standard and
active-set Bellman-Ford written directly in Finch, run on the same graph.

| Variant | Mean | Min |
|---|---|---|
| SciPy sparse BF | 396.76 ms | |
| Standard GLAM | 2.72 ms | 2.68 ms |
| Standard GLAM + active set pass | 10.06 ms | 5.71 ms |
| Active set pass output, written by hand | 5.09 ms | 5.03 ms |
| Manual active-set GLAM | 2.13 ms | 2.00 ms |
| Handwritten standard Bellman-Ford (Finch) | 2.13 ms | 2.05 ms |
| Handwritten active-set Bellman-Ford (Finch) | 1.56 ms | 1.39 ms |

The mean of the active set pass row is skewed by one slow run (±7.76 ms).

Run with `poetry run python benchmarking/bellman_ford/glam_kernel.py` and
`julia benchmarking/bellman_ford/handwritten_kernel.jl`.

### BFS

`benchmarking/bfs/glam_kernel.py` runs a level-synchronous BFS on SuiteSparse
SNAP/soc-Epinions1, made undirected (75888 nodes, 811480 non-zeros), from
source 0. The search takes 9 iterations. Times are over 5 runs after warmup,
and every version matches SciPy's result.
`benchmarking/bfs/handwritten_kernel.jl` is the push-pull Finch BFS from
GlamBenchmarks, run on the same graph.

| Variant | Mean | Min |
|---|---|---|
| SciPy BFS | 10.06 ms | |
| GLAM push-only BFS | 2.15 ms | 1.98 ms |
| GLAM manual push-pull BFS | 1.74 ms | 1.64 ms |
| Handwritten push-pull BFS (Finch) | 1.08 ms | 0.96 ms |

The handwritten Finch row is from an earlier run.

Run with `poetry run python benchmarking/bfs/glam_kernel.py` and
`julia benchmarking/bfs/handwritten_kernel.jl`.
