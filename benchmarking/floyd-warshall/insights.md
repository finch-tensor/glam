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
1. Am I benchmarking this correctly on my machine?
2. how does this perform on graphs of different sizes


Plots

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