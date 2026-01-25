# GLAM

GLAM is domain-specific language for representing graph algorithms in the language of linear algebra. Apart from being able to compile represent these algorithms in a concise format, GLAM also applies a number of optimizations to the code to make it more performant.

## Syntax
GLAM supports `while` loops and `einsum` expressions. Using such a restricted syntax we can represent a number of complex algorithms in just a few lines of code. As an example, the following GLAM code computes the all-pair shortest path distance using Floyd-Warshall algorithm.
```
   bellman_ford(G,D,n)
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

## Optimizations

### Active Set Optimization

Active set optimization for an iterative graph algorithm is based on the idea that not all nodes in a graph need to be processed in each iteration. It provides large gains for algorithms like Belman-Ford and Floyd-Warshall. GLAM is capable of automatically applying active set optimization wherever applicable.

#### Benchmarking

Floyd Warshall algorithm is an all-pair shortest path algorithm. It can benefit from the active set optimization since updates in a given iteration of the algorithm are based on a shortest path update from the previous iteration. We present two case studies where active set optimization provides large benefits

##### Sparse Graphs with large diameter
Graphs of this type run for a longer number of iterations and densify over time, the use of the active set in these cases allows us to iterate over only the vertices that have changed since the previous iteration.

The following is data collected from running the Floyd-Warshall algorithm on the `Gleich/usroads` network for a 3000x3000 sample.
```
[Graph Density: 0.00113] [Active Set Density: 0.00113]
[Graph Density: 0.00239] [Active Set Density: 0.00126]
[Graph Density: 0.00643] [Active Set Density: 0.00403]
[Graph Density: 0.02032] [Active Set Density: 0.01389]
[Graph Density: 0.05686] [Active Set Density: 0.03653]
[Graph Density: 0.11987] [Active Set Density: 0.06301]
[Graph Density: 0.19889] [Active Set Density: 0.07901]
[Graph Density: 0.29498] [Active Set Density: 0.09608]
[Graph Density: 0.33018] [Active Set Density: 0.03520]
```

The base implementation in this case uses `Dense(SparseByteMap(..))`. We perform an evalation on three samples of the graph and we can see that the speedup increases as the size of the graph increases. This speed up is a result of a few factors
   1. Active set optimization
   2. Switching distance matrix from sparse to dense as the algorithm gets denser

| Graph(sample) | Base (time(s)) | Active set (time(s)) | Speedup |
|-|-|-|-|
| `Gleich/usroads(2k x 2k)` | 3.90 | 1.66 | 2.35 |
| `Gleich/usroads(3k x 3k)` | 36.26 | 15.20 | 2.38 |
| `Gleich/usroads(4k x 4k)` | 272.24 | 97.31 | 2.80 |

##### Dense Graphs
As another benchmark we consider dense graphs which have long diameters. We consider the fictitious case of the DIMACS10/luxembourg_osm where we treat the fill-values as though they were filled but they do not affect the result.

| Graph(sample) | Base (time(s)) | Active set (time(s)) | Speedup |
|-|-|-|-|
| `DIMACS10/luxembourg_osm(1k x 1k)` | 4.34 | 0.81 | 5.36 |
| `DIMACS10/luxembourg_osm(2k x 2k)` | 44.13 | 5.78 | 7.63 |
| `DIMACS10/luxembourg_osm(3k x 3k)` | 152.36 | 18.55 | 8.21 |
| `DIMACS10/luxembourg_osm(4k x 4k)` | 451.51 | 56.12 | 8.04 |

# TODOs
1. How do we initialize variables within a glam program (right now we expect any variable being defined to be passed as input).
2. The active set rewrite ends up computing the active sum at the bottom of the loop using the previous active set, this means we always do one more iteration than we should. Can we optimize this (maybe we should utilize break for early exist rather than extending the if).
3. We need an algorithm to order the loops appropriately.
4. The active_sum needs to be set to 0 before computing the value (use `active_sum .= 0`)
5. Active set needs to be set to 0 before computing the value (use `G_active_2 .= false`)
6. The active set rewrite tries to instantiate G_prev by setting it equal to G, this is unnecessary since it happens within the loop already and also its wrong cuz it causes the first active set to think it should be 0.