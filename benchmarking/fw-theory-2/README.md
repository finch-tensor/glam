[joelmathew@Joels-MacBook-Pro] /Users/joelmathew/core/projects/glam.jl/benchmarking/fw-theory-2 ❯ julia bench.jl
------
[Floyd Warshall] Benchmark results for G (time taken(s))
[FW-Base-Sparse | t=1] Graph Density: 0.002998
[FW-Base-Sparse | t=2] Graph Density: 0.004994
[FW-Base-Sparse | t=3] Graph Density: 0.00898
[FW-Base-Sparse | t=4] Graph Density: 0.016928
[FW-Base-Sparse | t=5] Graph Density: 0.032728
[FW-Base-Sparse | t=6] Graph Density: 0.063944
[FW-Base-Sparse | t=7] Graph Density: 0.12484
[FW-Base-Sparse | t=8] Graph Density: 0.240488
[FW-Base-Sparse | t=9] Graph Density: 0.447208
[FW-Base-Sparse | t=10] Graph Density: 0.762344
[FW-Base-Sparse | t=11] Graph Density: 1.0
[FW-Base-Sparse | t=1] Graph Density: 0.002998
[FW-Base-Sparse | t=2] Graph Density: 0.004994
[FW-Base-Sparse | t=3] Graph Density: 0.00898
[FW-Base-Sparse | t=4] Graph Density: 0.016928
[FW-Base-Sparse | t=5] Graph Density: 0.032728
[FW-Base-Sparse | t=6] Graph Density: 0.063944
[FW-Base-Sparse | t=7] Graph Density: 0.12484
[FW-Base-Sparse | t=8] Graph Density: 0.240488
[FW-Base-Sparse | t=9] Graph Density: 0.447208
[FW-Base-Sparse | t=10] Graph Density: 0.762344
[FW-Base-Sparse | t=11] Graph Density: 1.0
fw_base_sparse: 6.022183775
[FW-Base-Sparse-Dense | t=1] Graph Density: 0.002998 [is_sparse: true]
[FW-Base-Sparse-Dense | t=2] Graph Density: 0.004994 [is_sparse: true]
[FW-Base-Sparse-Dense | t=3] Graph Density: 0.00898 [is_sparse: true]
[FW-Base-Sparse-Dense | t=4] Graph Density: 0.016928 [is_sparse: true]
[FW-Base-Sparse-Dense | t=5] Graph Density: 0.032728 [is_sparse: false]
[FW-Base-Sparse-Dense | t=6] Graph Density: 0.063944 [is_sparse: false]
[FW-Base-Sparse-Dense | t=7] Graph Density: 0.12484 [is_sparse: false]
[FW-Base-Sparse-Dense | t=8] Graph Density: 0.240488 [is_sparse: false]
[FW-Base-Sparse-Dense | t=9] Graph Density: 0.447208 [is_sparse: false]
[FW-Base-Sparse-Dense | t=10] Graph Density: 0.762344 [is_sparse: false]
[FW-Base-Sparse-Dense | t=11] Graph Density: 1.0 [is_sparse: false]
[FW-Base-Sparse-Dense | t=1] Graph Density: 0.002998 [is_sparse: true]
[FW-Base-Sparse-Dense | t=2] Graph Density: 0.004994 [is_sparse: true]
[FW-Base-Sparse-Dense | t=3] Graph Density: 0.00898 [is_sparse: true]
[FW-Base-Sparse-Dense | t=4] Graph Density: 0.016928 [is_sparse: true]
[FW-Base-Sparse-Dense | t=5] Graph Density: 0.032728 [is_sparse: false]
[FW-Base-Sparse-Dense | t=6] Graph Density: 0.063944 [is_sparse: false]
[FW-Base-Sparse-Dense | t=7] Graph Density: 0.12484 [is_sparse: false]
[FW-Base-Sparse-Dense | t=8] Graph Density: 0.240488 [is_sparse: false]
[FW-Base-Sparse-Dense | t=9] Graph Density: 0.447208 [is_sparse: false]
[FW-Base-Sparse-Dense | t=10] Graph Density: 0.762344 [is_sparse: false]
[FW-Base-Sparse-Dense | t=11] Graph Density: 1.0 [is_sparse: false]
fw_base_sparse_dns: 1.102906627
------