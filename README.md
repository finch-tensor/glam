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
            v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
            v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
            v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
            v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
            v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
            v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
            v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        Finch.@finch_kernel function kernel_d5acf450916343d28b6f1148d5ff4598(v0,v1,v2,v3,v4,v5,v6)
            v4 .= Inf
            for v7 = _
                for v8 = _
                    v4[v8] <<min>>= +(ifelse(v2[v7],v0[v7],v3[]),v1[v8,v7])
                end
            end
            v5 .= 0.0
            for v9 = _
                v5[v9] = min(v0[v9],v4[v9])
            end
            v6 .= false
            for v10 = _
                v6[v10] = <(v4[v10],v0[v10])
            end
            return v5,v1,v6
        end
    end)