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

GLAM supports scalars and tensors of any number of dimensions. Every argument, every tensor the function creates, and every scalar it defines has one format.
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

1. **Operators** (`equal`, `where`, `min`, `max`, and the names of the
   operators, such as `not`) apply to values. Every argument is an
   expression, so tensors are passed indexed, such as
   `where(active_D[i], D[i], Inf)` or `min(s[], 0)`.

   `first`, `second` and `secondi` are GraphBLAS multiplies, which only
   apply where both operands are stored, that is, differ from the fill of
   their tensor. `first(a, b)` is `a`, `second(a, b)` is `b`, and
   `secondi(a, b)` is the first index of the access `b`, such as `k` in

   ```
   y[i] min= second(A[i, k], x[k])     # min.second
   y[i] min= secondi(A[i, k], x[k])    # min.secondi, the least k
   ```

   `LowerStructuralOps` rewrites each into a `where` whose other branch is
   the identity of the statement's op, or the fill of the tensor an
   overwrite writes, so they are meant as the whole right-hand side.
2. **Attribute getters** read an attribute of a tensor, which is passed
   unindexed as their first argument. `size(T, k)` is the extent of axis `k`
   of `T`, where `k` is an integer literal. It lowers to Finch's `dimension`.

   ```
   n[] = size(G, 0)
   D = Tensor(size(G, 0) + 1)
   ```

3. **Custom kernel getters** bind a whole tensor to an attribute of another,
   computed outside of Finch kernels. Each is a statement of its own.

   ```
   P = transpose(X, 2, 0, 1)  # axis d of P is axis perm[d] of X, and P has its format
   G_T = transpose(G)       # the axes of G reversed, here transpose(G, 1, 0)
   c = stored(X)            # the entries X stores, and c is Scalar(0)
   r = stored(X, 0)         # the positions level 0 of X stores
   ```

   `transpose(X, perm...)` is `P[i_perm[0], ..., i_perm[n-1]] = X[i_0, ..., i_n-1]`
   for any tensor of two or more dimensions. It returns the transpose the
   caller provided for `X` by `perm`, if any, and otherwise copies `X` in a
   Finch kernel (see [Running programs](#running-programs)).
   `stored(X, d)` counts the positions level `d` of `X` stores, the innermost
   level by default: every position under each position above it for a dense
   level, and the occupied ones for a sparse level.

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

## Running programs

`GlamExecutor` compiles a program once, ahead of its calls, and is called with
a dict from the name of each argument to a list of its tensors:

```python
from glam.executor import GlamExecutor
from glam.ir.formats import scalar

executor = GlamExecutor(bfs_prgm, optimize="all", use_interpreter=False)
levels = executor({"G": [G, (G_T, (1, 0))], "source": [scalar(0)]})
```

- A scalar argument takes one tensor, such as `[scalar(0)]`.
- A tensor argument takes the tensor, `[X]`, followed by any number of its
  transposes as `(tensor, perm)` pairs, such as `[G, (G_T, (1, 0))]` or
  `[X, (P, (2, 0, 1)), (Q, (1, 0, 2))]`. Each must have the shape of `X` with
  its axes permuted by `perm` and the format of `X`. A `transpose(X, perm...)`
  in the program then returns the provided tensor instead of copying `X`, and
  a transpose of a provided tensor returns `X` or another provided tensor when
  the perms compose to it, such as `transpose(G_T)` returning `G`. Provided
  transposes belong to the caller and are never reused for other tensors.
- Every argument must be given, and nothing else. A scalar must have its
  declared format, such as `scalar(0)` for `Scalar(0)`.

`optimize` is a comma separated string of the optimizations to apply:
`active-set`, `push-pull`, or `all` for both, such as `optimize="active-set"`.
It defaults to `""`, which applies none. `use_interpreter=False` runs the
program as a generated Julia module, whose `glam_call` function registers the
provided transposes and calls the driver, so it never returns to Python until
the program does. By default the program is run by the Python interpreter of
Glam Assembly.

## Optimizations

**Push-pull traversal.** A reduction `A[...] f= g(...)` in a loop, where `g`
intersects its operands, may be cheapest in a different loop order on each
iteration, as in BFS. A tensor that can only be read in storage order fixes
the order of its indices. This holds for a tensor the loop redefines and for
the output, which is always written in storage order. Every loop order of the
statement's indices that visits each fixed tensor in storage order is a
candidate, as statements have few indices.

At runtime, the program costs every candidate order and runs the statement in
the cheapest one. An order costs the product of its levels, and a level costs
the least of the levels of the tensors its index reads, and at least 1. With
each tensor read in the orientation the order visits it, its level costs:

- its extent when dense, an overestimate for a filter;
- when sparse, the positions it stores per position the level above it
  stores, e.g. the stored entries of a sparse vector, or the entries per row
  of a Dense(SparseList) matrix.

Tensors read against their storage order are read through a transpose for
each orientation, which is computed once before the loop, or taken from the
caller (see above).


## Benchmarks

### Bellman-Ford

`benchmarking/bellman_ford/glam_kernel.py` runs single-source Bellman-Ford on
SuiteSparse HB/bcsstk15 (3948 nodes, 117816 non-zeros) from source 0 for the
39 iterations it takes to converge. Times are the minimum over 5 runs after
warmup (SciPy is a single run), and every variant matches SciPy's result.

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

| Variant | Time |
|---|---|
| SciPy BFS | 11.26 ms |
| GLAM push-only BFS | 2.11 ms |
| GLAM auto push-pull BFS (`optimize="all"`) | 5.26 ms |
| GLAM auto push-pull BFS (`optimize="all"`), `[G, G_T]` given | 2.39 ms |
| GLAM manual push-pull BFS, G_T as input | 2.10 ms |
| Handwritten push-pull BFS (Finch) | 0.97 ms |

Run with `poetry run python benchmarking/bfs/glam_kernel.py` and
`julia benchmarking/bfs/handwritten_kernel.jl`.
