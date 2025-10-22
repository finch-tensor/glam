# Insights

Floyd-Warshall is an all-pairs shortest path algorithm.
1. Challenges
   1. The Floyd Warshall algorithm may start of with a sparse graph but continues to become dense as the iterations continue.
   2. Floyd Warshall is known to perform asymptotically better on dense graphs (as compared to other algos). However, it performs well on hardware because of predicatable memory access patterns and lesser control flow.
2. What are the benefits of using a sparse compiler
   1. If we start out with a sparse-dense structure then this will automatically skip edges that cannot be relazed since it processes over only non-zeros (or non-infinities in this case). 
3. Ideas for GLAM
    1. We could start out with a sparse graph and as it becomes more dense we could change it from sparse to dense.

Questions
1. Why use a sparse compiler
2. Arent we introducing additional storage constraints by maintaining two active sets
   1. Maybe the answer to both these questions is that the active sets are sparse

## TODO
1. Plots to do
   1. Ablation plot showing performance of the various versions with various graphs
   2. ablation plot showing the reduction in search space with the varying active set options
2. Do the same thing for connected components
3. Look into paper for push-pull
4. Read the linear solvers paper
5. benchmark memory as well to see benefit of using sparse compiler
6. Benchmark against SuiteSparse.jl

## Plots

| Graph | Density (`num(E)/(num(v)^2)`) | Base Time Taken (s) | 1D Time Taken (s) |
|-|-|-|-|
| Pajek/EVA | 0.000093 | 2.25 | 1.51 |
| Pajek/California | 0.00017 | 7.28 | 7.25 |
| Pajek/GD06_Java | 0.0034 | 1.28 | 2.23 |
| Pajek/Roget | 0.0049 | 1.22 | 6.67 |
| vanHeukelum/cage8 | 0.011 | 4.50 | 13.96 |

![alt text](plots/assets/base-v-1d.png)


## Results after removing the unnecessary innermost if
------
Benchmark results for Pajek/GD06_Java (time taken(s))
fw_base_adv_finch_kernel: 1.191531101 [Correct: true]
fw_as_1d_finch_kernel: 3.326044088 [Correct: true]
------
------
Benchmark results for Pajek/California (time taken(s))
fw_base_adv_finch_kernel: 6.620521774 [Correct: true]
fw_as_1d_finch_kernel: 13.918914625 [Correct: true]
------
------
Benchmark results for Pajek/EVA (time taken(s))
fw_base_adv_finch_kernel: 2.225207473 [Correct: true]
fw_as_1d_finch_kernel: 1.844659651 [Correct: true]
------
------
Benchmark results for vanHeukelum/cage8 (time taken(s))
fw_base_adv_finch_kernel: 3.600132447 [Correct: true]
fw_as_1d_finch_kernel: 10.541730197 [Correct: true]
------
------
Benchmark results for Pajek/Roget (time taken(s))
fw_base_adv_finch_kernel: 1.12241618 [Correct: true]
fw_as_1d_finch_kernel: 4.280367266 [Correct: true]
------

## Without the active set check
------
Benchmark results for Pajek/GD06_Java (time taken(s))
fw_base_adv_finch_kernel: 1.195033889 [Correct: true]
fw_as_1d_finch_kernel: 4.318638431 [Correct: true]
------
------
Benchmark results for Pajek/California (time taken(s))
fw_base_adv_finch_kernel: 6.632691018 [Correct: true]
fw_as_1d_finch_kernel: 17.058519004 [Correct: true]
------
------
Benchmark results for Pajek/EVA (time taken(s))
fw_base_adv_finch_kernel: 2.234933334 [Correct: true]
fw_as_1d_finch_kernel: 2.615044397 [Correct: true]
------
------
Benchmark results for vanHeukelum/cage8 (time taken(s))
fw_base_adv_finch_kernel: 4.047149449 [Correct: true]
fw_as_1d_finch_kernel: 15.120861737 [Correct: true]
------
------
Benchmark results for Pajek/Roget (time taken(s))
fw_base_adv_finch_kernel: 0.99520418 [Correct: true]
fw_as_1d_finch_kernel: 4.324732854 [Correct: true]
------

## With the active set update moved to the end of the loop
------
Benchmark results for Pajek/GD06_Java (time taken(s))
fw_base_adv_finch_kernel: 1.199435375 [Correct: true]
fw_as_1d_finch_kernel: 0.92433006 [Correct: true]
------
------
Benchmark results for Pajek/California (time taken(s))
fw_base_adv_finch_kernel: 6.630009059 [Correct: true]
fw_as_1d_finch_kernel: 5.747601218 [Correct: true]
------
------
Benchmark results for Pajek/EVA (time taken(s))
fw_base_adv_finch_kernel: 2.206258684 [Correct: true]
fw_as_1d_finch_kernel: 1.851829578 [Correct: true]
------
------
Benchmark results for vanHeukelum/cage8 (time taken(s))
fw_base_adv_finch_kernel: 3.633992787 [Correct: true]
fw_as_1d_finch_kernel: 2.496534032 [Correct: true]
------
------
Benchmark results for Pajek/Roget (time taken(s))
fw_base_adv_finch_kernel: 0.962683929 [Correct: true]
fw_as_1d_finch_kernel: 1.080874122 [Correct: true]
------

## With active set in the initial dist = dist_prev loop
------
Benchmark results for Pajek/GD06_Java (time taken(s))
fw_base_adv_finch_kernel: 1.203236641 [Correct: true]
fw_as_1d_finch_kernel: 0.975117892 [Correct: true]
------
------
Benchmark results for Pajek/California (time taken(s))
fw_base_adv_finch_kernel: 6.955142269 [Correct: true]
fw_as_1d_finch_kernel: 5.625186994 [Correct: true]
------
------
Benchmark results for Pajek/EVA (time taken(s))
fw_base_adv_finch_kernel: 2.189129407 [Correct: true]
fw_as_1d_finch_kernel: 1.577436342 [Correct: true]
------
------
Benchmark results for vanHeukelum/cage8 (time taken(s))
fw_base_adv_finch_kernel: 3.63997509 [Correct: true]
fw_as_1d_finch_kernel: 2.426032392 [Correct: true]
------
------
Benchmark results for Pajek/Roget (time taken(s))
fw_base_adv_finch_kernel: 0.979622355 [Correct: true]
fw_as_1d_finch_kernel: 0.960380164 [Correct: true]
------

## Using 2D active set with 1D active set
------
Benchmark results for Pajek/GD06_Java (time taken(s))
fw_base_adv_finch_kernel: 1.215471631 [Correct: true]
fw_as_1d_finch_kernel: 0.977012172 [Correct: true]
fw_as_2d_finch_kernel: 0.694843358 [Correct: true]
------
------
Benchmark results for Pajek/California (time taken(s))
fw_base_adv_finch_kernel: 7.05847635 [Correct: true]
fw_as_1d_finch_kernel: 5.773399249 [Correct: true]
fw_as_2d_finch_kernel: 4.359403936 [Correct: true]
------
------
Benchmark results for Pajek/EVA (time taken(s))
fw_base_adv_finch_kernel: 2.209304468 [Correct: true]
fw_as_1d_finch_kernel: 1.591473165 [Correct: true]
fw_as_2d_finch_kernel: 2.048024116 [Correct: true]
------
------
Benchmark results for vanHeukelum/cage8 (time taken(s))
fw_base_adv_finch_kernel: 3.756728746 [Correct: true]
fw_as_1d_finch_kernel: 2.796154619 [Correct: true]
fw_as_2d_finch_kernel: 2.347927561 [Correct: true]
------
------
Benchmark results for Pajek/Roget (time taken(s))
fw_base_adv_finch_kernel: 1.016835232 [Correct: true]
fw_as_1d_finch_kernel: 1.080405809 [Correct: true]
fw_as_2d_finch_kernel: 0.885068513 [Correct: true]
------