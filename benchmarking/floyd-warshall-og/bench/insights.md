# Ideal case gains

To judge ideal case gains we need to consider base v 2D active set (without the non-concordant steps). This is an incorrect implementation of the algorithm but it establishes an upper bound on the maximum gains of the algorithm.

| Experiment | Gains | Inference |
|-|-|-|
| base v ideal 2D active set on cage9 | 3.5x | So in both cases we have 15 iterations. The base has running time complexity of `15n^3` whereas the 2D case has `5n^3 + 5n^2 + 5n` (rough approximation) and if we approximate then this should give like a 3x speedup. But essentially this goes to show that we need more tail end steps to realize active set optimization gains |
| base v ideal 2D active set on cage9 + epsilon fill | | This runs for less than 4 iterations. This is because as density increases Floyd Warshall may need lesser iterations to converge. This depends on whether there are sufficient alternate paths inside the graph that cause us to have to repeat iterations |
| base v ideal 2D active set on `sparse graph of N vertices with G[i,i]=0 and G[i,i+1]=1` | | This runs for `ceil(log(N,2)) + 1` iterations. Now as density increases we may see the number of iterations slightly increase before it decreasing heavily with greater density. The small increase is due to cases of the wrong minimum weight being calculated and then a need for recalculation. |

From the analysis so far its possible to roughly estimate that, the speedup of a dense graph with sparse subgraphs is bounded by the following equations
```
Speedup = 1 + num_sparse_iter/num_dense_iter
max(num_sparse_iter) = ceil(log(N,2)) + 1
```

This worked on a 4000x4000 transportation graph, maybe because large diameter?