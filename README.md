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



prompt: We're going to implement an optimization called active set optimization (create a file for it in the optimize folder for it). the
  file should do the following

  1. The optimization should construct a cfg
  2. Develop LoopInvariantAnalysis pass: this pass uses dataflow and does the following
        2.1. Transfer function: walk through the statements in a basic block, if for a statement its rhs is all loop invariant
  (based on the existing state) or is a literal then mark it as invariant as well. if the rhs is not all loop invariant/literal
  then mark the lhs tensor also as loop variant in the state
        2.2. Join: perform intersection
        2.3. Direction: forward
  4. Develop the active set pass: The pass should do the following (this is not dataflow) by looping through basic blocks
        4.1. if the basic block is not within a loop then continue to next basic block
        4.2. if the basic block is within a loop then do the following
               4.2.1. for each statement that has atleast one non-loop-invariant variable in rhs and the operation involved in that
  statement is idempotent (we can maintain a list of idempotent ops that you can compare against, for now you can jsut put min and
  max as idempotent ops). In a seperate dict keyed by this statement id, add as value all the non-loop-invariant variables. In a
  seperate dict mark all these non-loop-invariant variables as true (i.e. we are saying that active sets need to be generated for
  these variables)
               4.2.2. When you reach a basic block where a variable in the active set list then we insert at the end of those basic
  blocks, non_loop_invar_var_active = new_non_loop_invar_var_name - non_loop_invar_var_name; non_loop_invar_var_name =
  new_non_loop_invar_var_name; then we also do an if all the active sets are empty then we break;
               4.2.3. Now we go back to all the marked statements from 4.2.1. and we modify the op from A = <idem-op>(B,C) where B
  is non-loop-invariant and C is loop invariant and we transformt he statement to B_active = B.where(active, B, identity element of
  idem-op) ; A = <idem-op>(A,<idem-op>(B_active,C))