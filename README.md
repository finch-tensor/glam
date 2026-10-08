# GLAM

GLAM is domain-specific language for representing array programs with loops. Apart from being able to represent these programs in a concise format, GLAM also applies a number of loop-aware optimizations to the code to make it more performant. Graph algorithms implemented in the language of linear algebra is a good example of programs that can be compiled and optimized by GLAM.

## Normalized GLAM programs

Before lowering to Finch Logic, GLAM normalizes a parsed program under these
conditions:

1. `EagerArgHoisting` materializes every `if` and `while` predicate into a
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

## Benchmarks

### Bellman-Ford

`benchmarking/bellman_ford/glam_kernel.py` runs single-source Bellman-Ford on
SuiteSparse HB/bcsstk15 (3948 nodes, 117816 non-zeros) from source 0 for the
39 iterations it takes to converge. Times are the mean of 5 runs after warmup,
and every variant matches SciPy's result.

| Variant | Time |
|---|---|
| SciPy sparse BF | 381.78 ms |
| Standard GLAM | 3.50 ms |
| Standard GLAM + active set pass | 7.27 ms |
| Active set pass output, written by hand | 6.73 ms |
| Manual active-set GLAM | 3.39 ms |

The active set pass peels the first loop iteration and masks the rest, but
each masked iteration still makes two full min-plus passes over G, one for the
active result and one for the update, so it is slower than the standard
program. The manual version makes one masked pass per iteration and stops once
no distance changes.

Run with `poetry run python benchmarking/bellman_ford/glam_kernel.py`.
