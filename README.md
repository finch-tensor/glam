# GLAM

GLAM is a domain-specific language for representing graph algorithms using control flow over einsums. Many graph algorithms can be represented concisely in this language. Representing graph algorithms in this format allows us to optimize them more easily. We present three novel graph optimizations as compiler rewrites: active sets, push-pull, and delta-stepping. These generalize optimizations that were previously specific to certain algorithms. The GLAM compiler performs these optimizations and defers to a sparse tensor compiler for lowering to efficient kernels.

## Language

A GLAM program consists of two blocks: a function block and a format block. The function specifies the graph algorithm using einsum statements, fixed-point loops, while loops, if/else branches, break, and return. The format block specifies the format of each tensor. A list of graph algorithms written in this language can be found [here](src/glam/algorithms/).

```
function sssp(G, source)
    n = size(G, 0)
    D = Tensor(n[])
    D_new = Tensor(n[])

    D[i] = Inf
    D[source[]] = 0.0
    fixpoint(D)
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
    end
    return D
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
n: Scalar(0)
```

### Formats

GLAM supports scalars and tensors of any number of dimensions. 

1. **Scalars** are created as follows

```
s[] += A[i]      # a reduction, starting from the identity of +
t[] = 0          # an assignment
```

2. **Tensors** are created as follows:

```
D = Tensor(n[])          # a vector of n fills
D = Tensor(size(G, 0))   # a vector of size(G, 0) fills
```

### Einsum statements

Einsum statements form the corner stone of the language, allowing users to specify data-parallel regions of code. GLAM supports three types of einsum statements.

| Kind | Form | Indices |
| --- | --- | --- |
| Elementwise | `active[i] = D[i] != D_new[i]` | statements evaluate at every index of the tensor |
| Reduction | `D_new[j] min= D[i] + G[i, j]` | statements reduce expression with operation over the indices that
   appear only on the right-hand side. |
| In-place | `A[idxs] op= expr` | statements use the same syntax as reductions but reduce
   over no indices. They fold `expr` into the current value of `A`. |

## Running programs

`GlamExecutor` compiles a program once, ahead of its calls, and is called with
a dict from the name of each argument to a list of its tensors:

```python
from glam.executor import GlamExecutor
from glam.ir.formats import scalar

executor = GlamExecutor(bfs_prgm, optimize="all")
levels = executor({"G": [G], "source": [scalar(0)]})
```

Examples of compiled GLAM code can be found [here](compiled_kernels/)

## Optimizations

GLAM performs several optimizations on the input program. In addition to common optimizations such as copy propagation, LICM, and dead-code elimination, GLAM introduces three novel optimizations:

1. Active Sets: Introduce active masks to track input variable changes across iterations to avoid recomputation of regions of the output that map to unchanged input regions.
2. Push-Pull: Use a sparsity-based cost model to pick between access patterns for loop-invariant tensors at runtime, allowing improved performance as the density of loop-dependent variables changes throughout program execution.
3. Delta-Stepping: Lower a single fixed-point to a series of smaller fixed-points that depend on each other sequentially. This allows us to avoid redundant work that would be done in the larger single fixed point.
