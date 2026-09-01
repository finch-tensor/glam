# GLAM

GLAM is domain-specific language for representing array programs with loops. Apart from being able to represent these programs in a concise format, GLAM also applies a number of loop-aware optimizations to the code to make it more performant. Graph algorithms implemented in the language of linear algebra is a good example of programs that can be compiled and optimized by GLAM.

## Syntax
Features of the GLAM programming language is as follows

1. All GLAM programs need to be enclosed within a function.
2. GLAM supports only two types of statements: `while` loops and `einsum` expressions. 
3. Einsum expressions in GLAM support the following operators
    - Assignment (`=`): RHS is assigned to LHS, provided that both have the same dimension.
    - Reduction (`<op>=`): RHS is reduced across a dimension using operator `op` and assigned to LHS.
    - In-place Reduction (`<op>=:`): RHS is reduced across a dimension using operator `op` and combined with the existing value of the LHS, i.e. `lhs = op(lhs, reduce(op,rhs))`.


Using such a restricted syntax we can represent a number of complex algorithms in just a few lines of code. As an example, the following GLAM code computes the single-pair shortest path distance using Bellman Ford algorithm.
```
   function bellman_ford(G,D,n)
        t[] = 0
        while t[] < n[]
            D[j] min= D[i] + G[i,j]
            t[] = t[] + 1
        end
        return D
    end
```

Examples of other graph algorithms can be found in the `examples\EinsumGraphAlgorithms.jl`.

## Setup
Glam uses poetry for packaging, use the following command to install glam and dev dependencies
```bash
poetry install --extras test
```

## Contributions
These are contributions outside this repo which relate directly to the code here
1. https://github.com/finch-tensor/finch-tensor-lite/pull/386




# Working


eval(let
    v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))         # D (input)
    v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1)) # G (graph matrix)
    v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))        # active (input mask)
    v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))                              # inf scalar
    v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))                              # inf scalar
    v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))        # new_dists intermediate
    v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))        # D (updated output)
    v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))        # active (updated output)
Finch.@finch_kernel function kernel_active_relax(v0, v1, v2, v3, v4, v5, v6, v7)
    # 1. Compute minimum over active rows: min_{i in active}(D[i] + G[i, j])
    v5 .= Inf
    for v8 = _
        for v9 = _
            v5[v9] <<min>>= +(ifelse(v2[v8], v0[v8], v3[]), ifelse(v2[v8], v1[v9, v8], v4[]))
        end
    end

    # 2. Update distance vector: D[j] = min(D[j], new_dists[j])
    v6 .= 0.0
    for v10 = _
        v6[v10] = min(v0[v10], v5[v10])
    end

    # 3. Mark newly discovered closer paths: active[j] = (new_dists[j] < D[j])
    v7 .= false
    for v11 = _
        v7[v11] = <(v5[v11], v0[v11])
    end

    return v6, v1, v7
end
end)