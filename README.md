# GLAM

GLAM is domain-specific language for representing graph algorithms using control flow over einsums. A number of graph algorithms can be represented in a concise format through this language. Additionally, the GLAM compiler applies several loop-aware optimizations to improve the performance of compiled code. The GLAM IR is compiled down to sparse kernels that are invoked through an execution layer. 

## Language

A GLAM program is built from `while` loops, `if`/`else` branches, `break`,
`continue`, `return`, and einsum statements. 

Each einsum statement is one of four kinds, decided by its assignment operator and by how the indices on the left-hand side (`lhs_idxs`) compare to the indices that appear on the right-hand side (`rhs_idxs`).

| Kind | Form | Indices |
| --- | --- | --- |
| Elementwise | `A[lhs_idxs] = expr` | `set(lhs_idxs) == set(rhs_idxs)` |
| Reduction | `A[lhs_idxs] op= expr` | `set(lhs_idxs) < set(rhs_idxs)` |
| In-place | `A[lhs_idxs] op= expr` | `set(lhs_idxs) == set(rhs_idxs)` |
| Eager | `A[lhs_idxs] = eager_op(args)` | `rhs_idxs` is empty |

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

4. **Eager** statements construct a new tensor by calling an eager operation
   (defined in `src/glam/ir/glam_op.py`) on scalar arguments. The shape of `A`
   comes from the arguments rather than from indices, so `lhs_idxs` only name
   its dimensions. Eager operations are evaluated by GLAM directly instead of
   being compiled into a kernel.

   ```
   D[i] = full(n[], Inf)    # n entries, all Inf
   idx[i] = arange(n[])     # 0, 1, ..., n - 1
   ```

   An eager operation nested inside another expression is hoisted into its
   own eager statement during normalization (see below).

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
| SciPy sparse BF | 374.94 ms |
| Standard GLAM | 2.78 ms |
| Standard GLAM + active set pass | 5.65 ms |
| Active set pass output, written by hand | 5.06 ms |
| Manual active-set GLAM | 1.98 ms |

Run with `poetry run python benchmarking/bellman_ford/glam_kernel.py`.

### BFS

`benchmarking/bfs/glam_kernel.py` runs a level-synchronous BFS on SuiteSparse
SNAP/soc-Epinions1, made undirected (75888 nodes, 811480 non-zeros), from
source 0. The search takes 9 iterations. Times are over 5 runs after warmup,
and every version matches SciPy's result.
`benchmarking/bfs/handwritten_kernel.jl` is the push-pull Finch BFS from
GlamBenchmarks, run on the same graph.

| Variant | Mean | Min |
|---|---|---|
| SciPy BFS | 12.61 ms | |
| GLAM push-only BFS | 6.37 ms | 2.09 ms |
| GLAM manual push-pull BFS | 5.38 ms | 3.63 ms |
| Handwritten push-pull BFS (Finch) | 1.08 ms | 0.96 ms |

The manual push-pull row is the average of 10 benchmark runs' means and the
best of their minimums; each run's minimum fell between 3.63 ms and 3.87 ms.
Both GLAM means are skewed by occasional slow runs which need to be debugged
further.

Run with `poetry run python benchmarking/bfs/glam_kernel.py` and
`julia benchmarking/bfs/handwritten_kernel.jl`.
