# GLAM

GLAM is domain-specific language for representing graph algorithms using control flow over einsums. A number of graph algorithms can be represented in a concise format through this language. Additionally, the GLAM compiler applies several loop-aware optimizations to improve the performance of compiled code. The GLAM IR is compiled down to sparse kernels that are invoked through an execution layer. 

## Language

A GLAM program is built from `while` loops, `if`/`else` branches, `break`,
`continue`, `return`, and einsum statements. 

Each einsum statement is one of three kinds, decided by its assignment operator and by how the indices on the left-hand side (`lhs_idxs`) compare to the indices that appear on the right-hand side (`rhs_idxs`). All operations within einsum statements are pointwise.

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
   of `op`, so `A` is overwritten and its previous value is not read.

   ```
   # reduces over i
   D_mask[j] min= where(active_D[i], D[i], Inf) + G[i, j]
   ```

3. **In-place** statements use the same `op=` syntax as reductions but reduce
   over no indices. They fold `expr` into the current value of `A`, which must
   already be defined:

   ```
   A[lhs_idxs] op= expr
   ```

   is equivalent to

   ```
   A[lhs_idxs] = op(A[lhs_idxs], expr)
   ```

### Normalized GLAM programs

Normalized GLAM programs satisfy the following properties
1. Eager operations (those defined in `src/glam/ir/glam_op.py`) always assign to an alias.
2. There is no overlap between alias listed in the lhs and rhs of a GLAM statement.

The `NORMALIZATION_PIPELINE` is responsible for normalizing the GLAM program.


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
