# GLAM

GLAM is domain-specific language for representing array programs with loops. Apart from being able to represent these programs in a concise format, GLAM also applies a number of loop-aware optimizations to the code to make it more performant. Graph algorithms implemented in the language of linear algebra is a good example of programs that can be compiled and optimized by GLAM.

## Normalized GLAM programs

Before grouping Einsums into kernel blocks, which are lowered to Finch
Notation kernels, GLAM normalizes a parsed program with the passes of
`NORMALIZATION_PIPELINE` under these conditions:

1. `EagerExprHoisting` materializes every `if` and `while` predicate into a
   scalar assignment. A `while` predicate is recomputed on each loop back-edge,
   including before a `continue`. It also materializes any non-literal,
   non-access argument to an eager-only operation into a scalar temporary.
2. An eager tensor-construction call nested inside another call is materialized
   into its own Einsum assignment. The original expression accesses that
   temporary instead. The eager-only operations are `arange` and `full`.

For example, the nested `arange` call below:

```
D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
```

is normalized to the equivalent program shape:

```
eager_tmp[i] = arange(n[])
D[i] = where(equal(eager_tmp[i], source[]), 0.0, D[i])
```

The temporary takes the consuming Einsum's indices, so it has the shape needed
by the surrounding expression. Top-level eager operations remain directly
interpreted by GLAM.

3. `RemoveReadWriteOverlapPass` makes sure no statement of a kernel block reads
   the tensor it writes. Such a statement writes a fresh tensor instead, which
   is copied back:

```
D[j] min= D[i] + G[i, j]
```

becomes

```
D_tmp[j] min= D[i] + G[i, j]
D[j] = D_tmp[j]
```

After normalization, `CopyPropagation` rewrites reads of copies to read their
sources, and `DeadCodeEliminationPass` removes the statements left unread.

## Benchmarks

### Bellman-Ford

`benchmarking/bellman_ford/glam_kernel.py` runs single-source Bellman-Ford on
SuiteSparse HB/bcsstk15 (3948 nodes, 117816 non-zeros) from source 0 for the
39 iterations it takes to converge. Times are the mean of 5 runs after warmup,
and every variant matches SciPy's result.

| Variant | Time |
|---|---|
| SciPy sparse BF | 391.68 ms |
| Standard GLAM | 2.78 ms |
| Standard GLAM + active set pass | 6.11 ms |
| Active set pass output, written by hand | 5.33 ms |
| Manual active-set GLAM | 2.29 ms |

Run with `poetry run python benchmarking/bellman_ford/glam_kernel.py`.
