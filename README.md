# glam.jl

## Active Set Optimization

Active set optimization is based on the idea that not all nodes in a graph need to be processed in each iteration of an iterative graph algorithm. It is known to provides large gains for the Belman-Ford algorithm. In this work we explore the benefits it can provide to other algorithms as well.

### Floyd-Warshall Algorithm
Floyd Warshall algorithm is an all-pair shortest path algorithm that performs as many iterations as there are vertices in the graph (although the graph usually converges much sooner, and we can break early by checking if the distance matrix has not changed since the previous iteration). Floyd-Warshall could benefit from the active set optimization since updates in a given iteration of the algorithm are based on a shortest path update from the previoud iteration.

We argue that it is possible to get around 10x speedup on certain graphs when using active set optimization. This work attempts to identify such cases. The complexity in identifying a case comes from the following observations
1. **Speedup in active set optimization increases with more iterations of the algorithm**
   1. An active set optimized and unoptimized version perform almost equally for the first few iterations since most shortest paths are changing. But active set optimization should provide large gains for subsequent iterations. 
   2. When dealing with graphs of low diameter the number of iterations are not sufficient to produce large gains.
   3. On the other hand graphs with larger diameters, run for a larger number of iterations and gains are more apparent. Additionally, the number of iterations required for a graph does increases only logarithimically to the diameter of the graph. So there is a limit to how many iterations we can get out of just increasing the diameter.
2. **Speedup in active set optimization is more apparent for dense graphs**
   1. As we iterate through Floyd-Warshall algorithm, with each iteration the distance matrix becomes more and more dense. This is where we start seeing benefits of active set optimization shine, since a naive implementation will have a lot more shortest paths to iterate over while the active version focuses on the ones that matter.
3. **Sparsity-aware datastructures matter**
   1. Using a sparse datastructure to hold dense data can kill performance (anything over 0.1 density) This has two implications for Floyd-Warshall algorithm
      1. _Distance matrix:_ Over time the distance matrix gets dense, so using a sparse representation of the distance matrix will perform poorly as the graph densifies
      2. _Active set:_ Similarly if the active set contains dense data then just the active set lookups itself will kill performance

So the ideal experiment is to run floyd-warshall on a sparse graph with long diameter which is capable of switching between sparse and dense datastructure types as the density of the graph changes.