# GLAM

GLAM is domain-specific language for representing graph algorithms in the language of linear algebra. Apart from being able to compile represent these algorithms in a concise format, GLAM also applies a number of optimizations to the code to make it more performant.

## Syntax
GLAM supports `while` loops and `einsum` expressions. Using such a restricted syntax we can represent a number of complex algorithms in just a few lines of code. As an example, the following GLAM code computes the all-pair shortest path distance using Floyd-Warshall algorithm.
```
   n, _ = size(G)
   t = 0
   while t < n
      G[i,j] <<min>>= G[i,k] + G[k,j]
      t += 1
   end
```

Examples of other graph algorithms can be found in the `examples\EinsumGraphAlgorithms.jl`.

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
Pending: Look for graphs in the DIMACS website


## AST

```
t[] = 0
while t[] < n[]
    G[i,j] min= G[i,k] + G[k,j]
    t[] += 1
end
```

```
GlamBody(
    bodies=(
        GlamEinsum(
            op=Literal(val=<function overwrite at 0x111978ea0>), 
            tns=Alias(name='t'),
            idxs=(), 
            arg=Literal(val=0)
        ), 
        GlamLoop(
            expr=Call(op=Literal(val=<built-in function lt>), args=(Access(tns=Alias(name='t'), idxs=()), Access(tns=Alias(name='n'), idxs=()))), 
            bodies=(
                GlamEinsum(
                    op=Literal(val=<function promote_min at 0x111978720>), 
                    tns=Alias(name='G'), 
                    idxs=(Index(name='i'), Index(name='j')), 
                    arg=Call(op=Literal(val=<built-in function add>), args=(Access(tns=Alias(name='G'), idxs=(Index(name='i'), Index(name='k'))), Access(tns=Alias(name='G'), idxs=(Index(name='k'), Index(name='j')))))
                ), 
                GlamEinsum(
                    op=Literal(val=<built-in function add>), 
                    tns=Alias(name='t'), 
                    idxs=(), 
                    arg=Literal(val=1)
                )
            )
        )
    )
)
```

## TODOs
- [x] Copy Einsum lark from the finch_einsum module
- [x] Modify the parser to support while and einsum
- [x] Generate AST for glam
- [x] Figure out what the finch notation ast should look like
   - should we use finch logic? - Likely not, it seems that finch logic is to fuse array operations like map, reduce and broadcast and we likely don't care about those
   - can we get the ast easily through julia? - https://finch-tensor.github.io/Finch.jl/stable/docs/internals/virtualization/
- [ ] Compile the finch notation to C to confirm it works as expected
- [ ] Figure out how to pass inputs to it and compile the code
- [ ] write rewriters to lower glam IR to finch notation