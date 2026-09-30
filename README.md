# GLAM

GLAM is domain-specific language for representing array programs with loops. Apart from being able to represent these programs in a concise format, GLAM also applies a number of loop-aware optimizations to the code to make it more performant. Graph algorithms implemented in the language of linear algebra is a good example of programs that can be compiled and optimized by GLAM.

## Normalized GLAM programs

Before lowering to Finch Logic, GLAM normalizes a parsed program under these
conditions:

1. Every `if` and `while` predicate is materialized into a scalar assignment.
   A `while` predicate is recomputed on each loop back-edge, including before a
   `continue`.
2. An eager tensor-construction call nested inside another call is materialized
   into its own Einsum assignment. The original expression accesses that
   temporary instead. The initial eager operations are `arange` and `full`.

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
by the surrounding expression. Eager constructors that are already the
top-level right-hand side are left unchanged.
