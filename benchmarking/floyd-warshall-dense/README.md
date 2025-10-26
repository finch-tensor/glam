# Floyd Warshall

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
No actually it worked cause its sparse but its still a good example

![alt text](image.png)

```
------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 19000) (time taken(s))
fw_base: 381.814291158
fw_as_1d: 299.616360555
fw_as_1_5d: 259.2969668
fw_as_2d: 44.70678154
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 19000)
[FW-Base | t=1] Active Computation: 64048012001
[FW-Base | t=2] Active Computation: 64048012001
[FW-Base | t=3] Active Computation: 64048012001
[FW-Base | t=4] Active Computation: 64048012001
[FW-Base | t=5] Active Computation: 64048012001
[FW-Base | t=6] Active Computation: 64048012001
[FW-Base | t=7] Active Computation: 64048012001
[FW-Base | t=8] Active Computation: 64048012001
[FW-Base | t=9] Active Computation: 64048012001
[FW-Base | t=10] Active Computation: 64048012001
[FW-1D | t=1] Active Computation: 64048012001
[FW-1D | t=2] Active Computation: 64038009501
[FW-1D | t=3] Active Computation: 63940401105
[FW-1D | t=4] Active Computation: 63741019272
[FW-1D | t=5] Active Computation: 62928368160
[FW-1D | t=6] Active Computation: 59778588912
[FW-1D | t=7] Active Computation: 51780942000
[FW-1D | t=8] Active Computation: 39360817745
[FW-1D | t=9] Active Computation: 17031524817
[FW-1D | t=10] Active Computation: 638719640
fw_as_1d: [Correct=true]
[FW-1.5D | t=1] Active Computation: 64048012001
[FW-1.5D | t=2] Active Computation: 63247611951
[FW-1.5D | t=3] Active Computation: 61422699837
[FW-1.5D | t=4] Active Computation: 59613795724
[FW-1.5D | t=5] Active Computation: 55579779472
[FW-1.5D | t=6] Active Computation: 47511746968
[FW-1.5D | t=7] Active Computation: 36018002250
[FW-1.5D | t=8] Active Computation: 24284137517
[FW-1.5D | t=9] Active Computation: 9172584573
[FW-1.5D | t=10] Active Computation: 320160020
fw_as_1_5d: [Correct=true]
[FW-2D | t=1] Active Computation: 64048012001
[FW-2D | t=2] Active Computation: 45359337
[FW-2D | t=3] Active Computation: 56694170
[FW-2D | t=4] Active Computation: 103305820
[FW-2D | t=5] Active Computation: 168354078
[FW-2D | t=6] Active Computation: 248534118
[FW-2D | t=7] Active Computation: 311709908
[FW-2D | t=8] Active Computation: 296650144
[FW-2D | t=9] Active Computation: 110915722
[FW-2D | t=10] Active Computation: 440110
fw_as_2d: [Correct=true]
------
```