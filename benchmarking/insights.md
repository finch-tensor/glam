# Insights

## NNZ analysis
------
[Floyd Warshall] Benchmark results for vanHeukelum/cage9 (time taken(s))
Starting fw_as_1_5d_finch_kernel
[t=1] Active count: 44136677304
[t=2] Active count: 44136677304
[t=3] Active count: 44136677304
[t=4] Active count: 44136677304
[t=5] Active count: 44136677304
[t=6] Active count: 44136677304
[t=7] Active count: 44136677304
[t=8] Active count: 44001862272
[t=9] Active count: 38930738370
[t=10] Active count: 25801815282
[t=11] Active count: 11611384614
[t=12] Active count: 3337067850
[t=13] Active count: 462413298
[t=14] Active count: 99955656
[t=15] Active count: 24985380
------
Starting fw_as_1d_finch_kernel
[t=1] Active count: 44136677304
[t=2] Active count: 44136677304
[t=3] Active count: 44136677304
[t=4] Active count: 44136677304
[t=5] Active count: 44136677304
[t=6] Active count: 44136677304
[t=7] Active count: 44136677304
[t=8] Active count: 44136249690
[t=9] Active count: 43516244730
[t=10] Active count: 36500056704
[t=11] Active count: 20154864954
[t=12] Active count: 6417273978
[t=13] Active count: 919359498
[t=14] Active count: 199600320
[t=15] Active count: 49942488
------
Starting fw_as_2d_finch_kernel
[t=1] Active count: 88273354608
[t=2] Active count: 1348616808
[t=3] Active count: 12027212724
[t=4] Active count: 57185138280
[t=5] Active count: 34812493956
[t=6] Active count: 11631821736
[t=7] Active count: 5039194212
[t=8] Active count: 1919548644
[t=9] Active count: 624655704
[t=10] Active count: 164182572
[t=11] Active count: 37107000
[t=12] Active count: 6749940
[t=13] Active count: 713868
[t=14] Active count: 84816
[t=15] Active count: 14136
------

## Plots

| Graph | Density (`num(E)/(num(v)^2)`) | 
|-|-|
| Pajek/EVA | 0.000093 | 
| Pajek/California | 0.00017 |
| Pajek/GD06_Java | 0.0034 |
| Pajek/Roget | 0.0049 |
| vanHeukelum/cage8 | 0.011 |

![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)

![alt text](image-3.png)


# Logs
```
------
[Floyd Warshall] Benchmark results for Pajek/GD06_Java (time taken(s))
fw_base_adv_finch_kernel: 1.202452966 [Correct: true]
fw_as_1d_finch_kernel: 0.932297051 [Correct: true]
fw_as_2d_finch_kernel: 0.67719702 [Correct: true]
------
------
[Floyd Warshall] Benchmark results for Pajek/California (time taken(s))
fw_base_adv_finch_kernel: 6.988542202 [Correct: true]
fw_as_1d_finch_kernel: 5.727197839 [Correct: true]
fw_as_2d_finch_kernel: 4.243203003 [Correct: true]
------
------
[Floyd Warshall] Benchmark results for Pajek/EVA (time taken(s))
fw_base_adv_finch_kernel: 2.185517741 [Correct: true]
fw_as_1d_finch_kernel: 1.782003172 [Correct: true]
fw_as_2d_finch_kernel: 2.074386314 [Correct: true]
------
------
[Floyd Warshall] Benchmark results for vanHeukelum/cage8 (time taken(s))
fw_base_adv_finch_kernel: 4.24443501 [Correct: true]
fw_as_1d_finch_kernel: 2.786684878 [Correct: true]
fw_as_2d_finch_kernel: 2.823534577 [Correct: true]
------
------
[Floyd Warshall] Benchmark results for Pajek/Roget (time taken(s))
fw_base_adv_finch_kernel: 1.248844111 [Correct: true]
fw_as_1d_finch_kernel: 1.046162051 [Correct: true]
fw_as_2d_finch_kernel: 1.011476791 [Correct: true]
------
[ Info: verify download of index files...
[ Info: reading database
EOFError()
┌ Warning: recreating database file
└ @ MatrixDepot ~/.julia/packages/MatrixDepot/4S7Oa/src/download.jl:59
[ Info: reading index files
[ Info: adding metadata...
[ Info: adding svd data...
[ Info: writing database
┌ Warning: exception during initialization: 'KeyError(MatrixDepot)'
└ @ MatrixDepot ~/.julia/packages/MatrixDepot/4S7Oa/src/MatrixDepot.jl:125
------
[Connected Components] Benchmark results for Pajek/GD06_Java (time taken(s))
cc_base_finch_kernel: 1.126553215 [Correct: true]
cc_as_1d_finch_kernel: 0.931280661 [Correct: true]
cc_as_2d_finch_kernel: 0.99793212 [Correct: true]
------
------
[Connected Components] Benchmark results for Pajek/California (time taken(s))
cc_base_finch_kernel: 0.239100623 [Correct: true]
cc_as_1d_finch_kernel: 0.335698276 [Correct: true]
cc_as_2d_finch_kernel: 0.617695415 [Correct: true]
------
------
[Connected Components] Benchmark results for vanHeukelum/cage8 (time taken(s))
cc_base_finch_kernel: 5.218576707 [Correct: true]
cc_as_1d_finch_kernel: 5.155449681 [Correct: true]
cc_as_2d_finch_kernel: 5.500844757 [Correct: true]
------
------
[Connected Components] Benchmark results for Pajek/Roget (time taken(s))
cc_base_finch_kernel: 4.944109792 [Correct: true]
cc_as_1d_finch_kernel: 3.799055291 [Correct: true]
cc_as_2d_finch_kernel: 4.195696697 [Correct: true]
------
------
[Connected Components] Benchmark results for Pajek/EVA (time taken(s))
cc_base_finch_kernel: 0.070632256 [Correct: true]
cc_as_1d_finch_kernel: 0.179808641 [Correct: true]
cc_as_2d_finch_kernel: 0.450348884 [Correct: true]
------
[ Info: verify download of index files...
[ Info: reading database
EOFError()
┌ Warning: recreating database file
└ @ MatrixDepot ~/.julia/packages/MatrixDepot/4S7Oa/src/download.jl:59
[ Info: reading index files
[ Info: adding metadata...
[ Info: adding svd data...
[ Info: writing database
┌ Warning: exception during initialization: 'KeyError(MatrixDepot)'
└ @ MatrixDepot ~/.julia/packages/MatrixDepot/4S7Oa/src/MatrixDepot.jl:125
------
[Transitive Reduction] Benchmark results for Pajek/GD06_Java (time taken(s))
tr_base_finch_kernel: 0.02039563 [Correct: true]
tr_as_1d_finch_kernel: 0.001658241 [Correct: true]
tr_as_2d_finch_kernel: 0.002800348 [Correct: true]
------
------
[Transitive Reduction] Benchmark results for Pajek/California (time taken(s))
tr_base_finch_kernel: 0.750695571 [Correct: true]
tr_as_1d_finch_kernel: 0.052076645 [Correct: true]
tr_as_2d_finch_kernel: 0.088039032 [Correct: true]
------
------
[Transitive Reduction] Benchmark results for Pajek/EVA (time taken(s))
tr_base_finch_kernel: 0.359532664 [Correct: true]
tr_as_1d_finch_kernel: 0.04159656 [Correct: true]
tr_as_2d_finch_kernel: 0.095144521 [Correct: true]
------
------
[Transitive Reduction] Benchmark results for vanHeukelum/cage8 (time taken(s))
tr_base_finch_kernel: 0.011402835 [Correct: true]
tr_as_1d_finch_kernel: 0.000870723 [Correct: true]
tr_as_2d_finch_kernel: 0.001278955 [Correct: true]
------
------
[Transitive Reduction] Benchmark results for Pajek/Roget (time taken(s))
tr_base_finch_kernel: 0.008180734 [Correct: true]
tr_as_1d_finch_kernel: 0.001051011 [Correct: true]
tr_as_2d_finch_kernel: 0.001350612 [Correct: true]
------
[ Info: verify download of index files...
[ Info: reading database
EOFError()
┌ Warning: recreating database file
└ @ MatrixDepot ~/.julia/packages/MatrixDepot/4S7Oa/src/download.jl:59
[ Info: reading index files
[ Info: adding metadata...
[ Info: adding svd data...
[ Info: writing database
┌ Warning: exception during initialization: 'KeyError(MatrixDepot)'
└ @ MatrixDepot ~/.julia/packages/MatrixDepot/4S7Oa/src/MatrixDepot.jl:125
------
[Transitive Closure] Benchmark results for Pajek/GD06_Java (time taken(s))
tc_base_finch_kernel: 1.037780399 [Correct: true]
tc_as_1d_finch_kernel: 0.858137514 [Correct: true]
tc_as_2d_finch_kernel: 0.926072304 [Correct: true]
------
------
[Transitive Closure] Benchmark results for Pajek/California (time taken(s))
tc_base_finch_kernel: 0.216112558 [Correct: true]
tc_as_1d_finch_kernel: 0.324601753 [Correct: true]
tc_as_2d_finch_kernel: 0.609114893 [Correct: true]
------
------
[Transitive Closure] Benchmark results for Pajek/EVA (time taken(s))
tc_base_finch_kernel: 0.056420665 [Correct: true]
tc_as_1d_finch_kernel: 0.186241064 [Correct: true]
tc_as_2d_finch_kernel: 0.42124155 [Correct: true]
------
------
[Transitive Closure] Benchmark results for vanHeukelum/cage8 (time taken(s))
tc_base_finch_kernel: 4.616134277 [Correct: true]
tc_as_1d_finch_kernel: 4.768143674 [Correct: true]
tc_as_2d_finch_kernel: 4.783478419 [Correct: true]
------
------
[Transitive Closure] Benchmark results for Pajek/Roget (time taken(s))
tc_base_finch_kernel: 3.718695484 [Correct: true]
tc_as_1d_finch_kernel: 3.429172454 [Correct: true]
tc_as_2d_finch_kernel: 4.46420012 [Correct: true]
------
```